import asyncio
import json
import shutil
import threading
import time
from urllib.request import urlopen

import cv2
import numpy as np
import pytest
import uvicorn
import yaml

from behavior_pipeline.web.app import create_app
from scripts.generate_ui_screenshots import CdpBrowserSession, _find_free_port, discover_browser_executable


@pytest.fixture
def workflow_browser(tmp_path, monkeypatch):
    browser_bin = discover_browser_executable()
    if not browser_bin:
        pytest.skip("Chromium, Chrome or Edge is required for these browser tests.")
    monkeypatch.setenv("BEHAVIOR_COMPUTE_PROFILES", str(tmp_path / "profiles.json"))
    config = tmp_path / "config.yml"
    config.write_text(yaml.safe_dump({
        "paths": {"analysis_root": str(tmp_path), "projects_root": str(tmp_path / "projects")},
        "cameras": ["Left", "Right"],
        "reference_camera": "Right",
        "bodyparts": ["nose"],
        "sync": {"mode": "bonsai_tsv"},
        "lightning_pose": {"multiview": False, "smooth_param": 3},
        "anipose": {"triangulation": {"score_threshold": 0.4, "optim": False}},
    }), encoding="utf-8")
    port = _find_free_port()
    server = uvicorn.Server(uvicorn.Config(
        create_app(default_config=config, db_path=tmp_path / "ui.db"),
        host="127.0.0.1", port=port, log_level="warning",
    ))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{port}"

    def exercise(script, *, record_socket=False, **args):
        async def run():
            async with CdpBrowserSession(browser_bin, 1360, 900, 1) as browser:
                if record_socket:
                    await browser.call("Page.addScriptToEvaluateOnNewDocument", {"source": """
                        const NativeWebSocket = window.WebSocket;
                        window.WebSocket = class extends NativeWebSocket {
                            constructor(...args) {
                                super(...args);
                                window.workflowSocket = this;
                            }
                        };
                    """})
                await browser.goto(url)
                await browser.evaluate("""
                    (async (input) => {
                        const app = await import('/static/app.js');
                        const get = id => document.getElementById(id);
                        const check = (condition, message) => { if (!condition) throw Error(message); };
                        const wait = async (condition, message) => {
                            const deadline = Date.now() + 12000;
                            while (!(await condition())) {
                                if (Date.now() >= deadline) throw Error(message);
                                await new Promise(resolve => setTimeout(resolve, 25));
                            }
                        };
                        const jsonResponse = (body, status = 200) => new Response(JSON.stringify(body), {
                            status, headers: {'Content-Type': 'application/json'}
                        });
                        const fetchActual = window.fetch;
                        const pathOf = url => new URL(url, location.origin).pathname;
                        const stubJob = () => ({job: {id: 'captured', status: 'completed',
                            config_path: app.state.activeConfigPath}});
                        await wait(() => app.state.configSnapshot, 'Workspace configuration did not load');
                        __SCRIPT__
                    })(__INPUT__)
                """.replace("__SCRIPT__", script).replace("__INPUT__", json.dumps(args)))

        asyncio.run(run())

    try:
        deadline = time.monotonic() + 10
        while True:
            try:
                with urlopen(f"{url}/api/health", timeout=1):
                    break
            except OSError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.05)
        yield exercise, config
    finally:
        server.should_exit = True
        thread.join(timeout=10)


def write_trial(trial, timestamps=False):
    trial.mkdir(parents=True)
    for camera in ("Left", "Right"):
        writer = cv2.VideoWriter(str(trial / f"{camera}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (32, 32))
        assert writer.isOpened()
        try:
            for index in range(8):
                writer.write(np.full((32, 32, 3), index * 10, dtype=np.uint8))
        finally:
            writer.release()
        if timestamps:
            (trial / f"{camera}-relative times.txt").write_text(
                "".join(f"{i} {i / 30:.9f} {100 + i / 30:.9f}\n" for i in range(8)),
                encoding="utf-8",
            )


def test_ingest_passes_zero_crf_and_rejects_empty_trial_selection(workflow_browser, tmp_path):
    exercise, _ = workflow_browser
    write_trial(tmp_path / "trial")
    exercise("""
        const calls = [];
        window.fetch = (url, opts) => {
            const path = pathOf(url);
            if (opts?.method === 'POST' && ['/api/ingest', '/api/config/active-run'].includes(path)) {
                calls.push({path, body: JSON.parse(opts.body)});
                return Promise.resolve(jsonResponse(stubJob()));
            }
            if (path === '/api/jobs/captured/logs') {
                return Promise.resolve(jsonResponse({...stubJob(), logs: []}));
            }
            return fetchActual(url, opts);
        };
        await app.switchView('step-ingest');
        get('ingest-source-dir').value = input.root;
        get('ingest-crf').value = '0';
        get('btn-launch-ingest').click();
        await wait(() => calls.length === 1, 'Import did not submit');
        check(calls[0].body.crf === 0, 'Lossless CRF was replaced');
        const trial = document.querySelector('.trial-scope-cb');
        check(trial && trial.checked, 'Trial missing from Ingest');
        trial.checked = false;
        get('btn-save-trial-selection').click();
        check(calls.length === 1, 'An unchecked selection would have enabled every trial');
        check(document.getElementById('trials-matrix-table').textContent.includes('Needs Verification'),
              'No timestamps should be marked as needing verification');
    """, root=str(tmp_path))


def test_adopt_activates_verified_folder_and_rig_can_return_to_base(workflow_browser, tmp_path):
    if not shutil.which("ffprobe"):
        pytest.skip("ffprobe is required for trial adoption.")
    exercise, _ = workflow_browser
    # Use a reserved subdirectory so the base workspace does not discover this trial.
    adopted = tmp_path / "outputs" / "existing videos"
    write_trial(adopted / "trial", timestamps=True)
    new_base = tmp_path / "different workspace data"
    new_base.mkdir()
    exercise("""
        await app.switchView('step-ingest');
        document.querySelector('[data-ingest-mode="adopt"]').click();
        get('adopt-source-dir').value = input.adopted;
        get('btn-launch-ingest').click();
        await wait(() => app.state.pipelineStatus?.analysis_root === input.adopted,
                   'Successful adoption did not activate its trial folder');
        check(app.state.pipelineStatus.configured_trials === 1, 'Adopted trial missing');
        check(app.state.activeConfigPath === input.config, 'Adoption opened a different rig configuration');
        await app.switchView('step-setup');
        get('cfg-analysis-root').value = input.new_base;
        get('btn-save-full-config').click();
        await wait(() => app.state.pipelineStatus?.analysis_root === input.new_base,
                   'A changed Working Folder left the previous run active');
        const snap = await app.getWorkspaceConfig();
        check(Object.values(snap.config.paths.analysis_roots).includes(input.adopted),
              'Switching to the base erased the saved run');
        check(get('active-run-select').value === '', 'Run selector did not show the base folder');
    """, adopted=str(adopted), new_base=str(new_base), config=str(tmp_path / "config.yml"))


def test_failed_adoption_keeps_current_run(workflow_browser, tmp_path):
    exercise, _ = workflow_browser
    adopted = tmp_path / "outputs" / "existing videos"
    write_trial(adopted / "trial")
    exercise("""
        await app.switchView('step-ingest');
        document.querySelector('[data-ingest-mode="adopt"]').click();
        get('adopt-source-dir').value = input.adopted;
        window.fetch = (url, opts) => {
            const path = pathOf(url);
            if (path === '/api/pipeline/run-sequence') {
                return Promise.resolve(jsonResponse({job: {...stubJob().job, status: 'failed'}}));
            }
            if (path === '/api/jobs/captured/logs') {
                return Promise.resolve(jsonResponse({logs: []}));
            }
            return fetchActual(url, opts);
        };
        get('btn-launch-ingest').click();
        await wait(() => get('global-toast').textContent.includes('Adoption failed'), 'Failure was not reported');
        const snapshot = await app.getWorkspaceConfig();
        check(snapshot.resolved_paths.analysis_root === input.root && !snapshot.config.paths.analysis_roots,
              'A failed adoption changed the active workspace');
    """, root=str(tmp_path), adopted=str(adopted))


def test_failed_annotation_save_keeps_frame_and_blocks_dataset_build(workflow_browser, tmp_path):
    exercise, _ = workflow_browser
    write_trial(tmp_path / "trial")
    exercise("""
        await app.apiPost('/api/annotator/extract', {frame_selection: 'uniform', num_frames: 3});
        await app.switchView('step-label');
        await wait(() => get('ann-multicam-grid').querySelector('canvas') &&
                         document.querySelectorAll('#ann-bp-palette .bp-item').length > 0 &&
                         get('ann-dirty-badge').textContent === 'Saved',
                   'Labeling canvas and palette did not finish loading');
        await new Promise(resolve => setTimeout(resolve, 30));
        let fail = true;
        let saveCount = 0;
        let buildCount = 0;
        window.fetch = (url, opts) => {
            const path = pathOf(url);
            if (opts?.method === 'POST' && path === '/api/annotator/frame') {
                saveCount++;
                if (fail) return Promise.resolve(jsonResponse({detail: 'Simulated disk write failure'}, 500));
            }
            if (opts?.method === 'POST' && path === '/api/annotator/build-lp') {
                buildCount++;
                return Promise.resolve(jsonResponse(stubJob()));
            }
            return fetchActual(url, opts);
        };
        const canvas = get('ann-multicam-grid').querySelector('canvas');
        const rect = canvas.getBoundingClientRect();
        canvas.dispatchEvent(new MouseEvent('mousedown', {
            clientX: rect.left + rect.width / 2, clientY: rect.top + rect.height / 2
        }));
        const original = get('ann-frame-counter').textContent;
        check(get('ann-dirty-badge').textContent === 'Unsaved', 'Click did not edit a point');
        get('btn-ann-next').click();
        await wait(() => saveCount === 1 && get('global-toast').textContent.includes('disk write failure'), 'Save failure not surfaced');
        check(get('ann-frame-counter').textContent === original, 'Failed save advanced the frame');
        check(get('ann-dirty-badge').textContent === 'Unsaved', 'Failed save cleared the draft');
        get('btn-ann-build-lp').click();
        await wait(() => saveCount === 2, 'Dataset build did not try to save');
        await app.switchView('step-train');
        check(app.state.activeView === 'step-label' && buildCount === 0, 'A failed save allowed a destructive transition');
        fail = false;
        get('btn-ann-next').click();
        await wait(() => get('ann-frame-counter').textContent !== original, 'Retry did not advance');
        get('btn-ann-prev').click();
        await wait(() => get('ann-frame-counter').textContent === original, 'Could not return to saved frame');
        const frame = await app.apiGet('/api/annotator/frame?' + new URLSearchParams({
            session_id: get('ann-session-select').value,
            frame_name: get('ann-frame-select').selectedOptions[0].textContent,
        }));
        check(Number.isFinite(frame.cameras.Left.keypoints.nose.x), 'Retry did not persist the original edit');
    """)


def _write_valid_calibration(calib_dir, cameras=("Left", "Right")):
    calib_dir.mkdir(parents=True, exist_ok=True)
    cam_tokens = ", ".join(f'"{c}"' for c in cameras)
    (calib_dir / "config.toml").write_text(
        f'nesting = 0\n\n[calibration]\nboard_type = "checkerboard"\nboard_size = [6, 9]\nboard_square_side_length = 20.0\n\n[cameras]\nnames = [{cam_tokens}]\n',
        encoding="utf-8",
    )
    blocks = []
    for idx, cam in enumerate(cameras):
        tx = float(idx * 45)
        blocks.append(
            f"[cam_{idx}]\n"
            f'name = "{cam}"\n'
            "size = [32, 32]\n"
            "matrix = [[50.0, 0.0, 16.0], [0.0, 50.0, 16.0], [0.0, 0.0, 1.0]]\n"
            "distortions = [0.0, 0.0, 0.0, 0.0]\n"
            f"rotation = [0.0, {idx * 0.15:.2f}, 0.0]\n"
            f"translation = [{tx:.1f}, 0.0, 120.0]\n"
        )
    blocks.append("[metadata]\nerror = 0.35\n")
    (calib_dir / "calibration.toml").write_text("\n".join(blocks), encoding="utf-8")


def test_training_rebuild_saves_form_and_force_targets_ensemble(workflow_browser, tmp_path):
    exercise, _ = workflow_browser
    exercise("""
        await app.switchView('step-train');
        check(get('btn-run-train').disabled && get('btn-train-rebuild-lp').disabled,
              'Train buttons must be gated when no labeled frames or LP dataset exist');
    """)
    for cam in ("Left", "Right"):
        lp_cfg = tmp_path / "projects" / f"LP_{cam}_default_sv" / "config.yaml"
        lp_cfg.parent.mkdir(parents=True, exist_ok=True)
        lp_cfg.write_text("data: {}\n", encoding="utf-8")
    exercise("""
        const calls = [];
        window.fetch = (url, opts) => {
            const path = pathOf(url);
            if (opts?.method === 'POST' && ['/api/annotator/build-lp', '/api/pipeline/run'].includes(path)) {
                calls.push({path, body: JSON.parse(opts.body)});
                return Promise.resolve(jsonResponse(stubJob()));
            }
            if (path === '/api/jobs/captured/logs') {
                return Promise.resolve(jsonResponse({...stubJob(), logs: []}));
            }
            return fetchActual(url, opts);
        };
        await app.refreshPipelineStatus();
        await app.switchView('step-train');
        check(!get('btn-run-train').disabled && !get('btn-train-rebuild-lp').disabled,
              'Train buttons remained disabled after LP dataset became available');
        document.querySelector('[data-train-viewmode="multiview"]').click();
        get('cfg-lp-backbone').value = 'resnet50';
        get('cfg-lp-h').value = '320';
        get('cfg-lp-w').value = '384';
        get('train-ensemble-n').value = '3';
        get('cfg-lp-w').dispatchEvent(new Event('input'));
        await app.switchView('step-ingest');
        await app.switchView('step-train');
        check(get('cfg-lp-w').value === '384', 'Refreshing training discarded an edited option');
        get('btn-run-train').click();
        await wait(() => get('global-toast').textContent.includes('Rebuild LP Dataset'), 'Train allowed a stale scaffold');
        check(calls.length === 0, 'Training submitted before its dataset matched the form');
        get('btn-train-rebuild-lp').click();
        await wait(() => calls.length === 1 && !get('btn-run-train').disabled, 'Rebuild did not finish');
        const options = (await app.getWorkspaceConfig()).config.lightning_pose;
        check(options.multiview && options.backbone === 'resnet50' &&
              options.image_height === 320 && options.image_width === 384, 'Rebuild used stale settings: ' + JSON.stringify(options));
        get('train-force').checked = true;
        get('btn-run-train').click();
        await wait(() => calls.length === 2, 'Training did not submit');
        check(JSON.stringify(calls[1].body.slots) === '[0,1,2]', 'Forced training targeted an incomplete ensemble');
    """)


def test_eks_and_triangulation_use_current_controls_without_dropping_config(workflow_browser, tmp_path):
    exercise, _ = workflow_browser
    exercise("""
        await app.switchView('step-track');
        check(document.querySelector('[data-track-substep="eks"]').disabled &&
              document.querySelector('[data-track-substep="eks2anipose"]').disabled,
              'EKS and Format 2D must be disabled before predictions exist');
        await app.switchView('step-triangulate');
        check(get('btn-run-triangulate').disabled,
              'Triangulate must be disabled before calibration and 2D pose HDF5s exist');
    """)
    trial = tmp_path / "trial"
    write_trial(trial, timestamps=True)
    pred_dir = trial / "predictions" / "default_sv" / "model_0"
    pose2d_dir = trial / "pose-2d" / "default_sv"
    pred_dir.mkdir(parents=True, exist_ok=True)
    pose2d_dir.mkdir(parents=True, exist_ok=True)
    for cam in ("Left", "Right"):
        (pred_dir / f"{cam}.csv").write_text("scorer,model,model\nbodyparts,nose,nose\ncoords,x,y\n0,1.0,2.0\n", encoding="utf-8")
        (pose2d_dir / f"{cam}.h5").write_bytes(b"stub")
    _write_valid_calibration(tmp_path / "calibration", ("Left", "Right"))
    exercise("""
        const calls = [];
        window.fetch = (url, opts) => {
            const path = pathOf(url);
            if (opts?.method === 'POST' && ['/api/pipeline/run', '/api/pipeline/run-sequence'].includes(path)) {
                calls.push({path, body: JSON.parse(opts.body)});
                return Promise.resolve(jsonResponse(stubJob()));
            }
            if (path === '/api/jobs/captured/logs') {
                return Promise.resolve(jsonResponse({...stubJob(), logs: []}));
            }
            return fetchActual(url, opts);
        };
        await app.refreshPipelineStatus();
        await app.switchView('step-track');
        check(!document.querySelector('[data-track-substep="eks"]').disabled &&
              !document.querySelector('[data-track-substep="eks2anipose"]').disabled,
              'EKS and Format 2D did not unlock once predictions existed');
        get('cfg-lp-smooth').value = '7.5';
        document.querySelector('[data-track-substep="eks"]').click();
        await wait(() => calls.length === 1, 'EKS did not submit');
        check((await app.getWorkspaceConfig()).config.lightning_pose.smooth_param === 7.5,
              'Individual EKS ignored the smoothness field');
        document.querySelector('.track-slot-cb').checked = true;
        document.querySelector('[data-track-substep="eks2anipose"]').click();
        await wait(() => calls.length === 2, '2D formatting did not submit');
        check(!calls[1].body.slots && !calls[1].body.force, 'A prediction slot forced 2D formatting');
        await app.switchView('step-triangulate');
        check(!get('btn-run-triangulate').disabled,
              'Triangulate did not unlock once calibration and pose-2d HDF5s existed');
        get('triangulate-score-threshold').value = '0.55';
        get('btn-run-triangulate').click();
        await wait(() => calls.length === 3, 'Triangulation did not submit');
        check(calls[2].body.score_threshold === 0.55, 'Triangulation ignored the threshold');
        const tri = (await app.getWorkspaceConfig()).config.anipose.triangulation;
        check(tri.optim === false && tri.score_threshold === 0.4,
              'Editing a job option rewrote the saved Anipose section');
    """)


def test_charuco_round_trip_and_calibration_import_path(workflow_browser, tmp_path):
    exercise, _ = workflow_browser
    exercise("""
        const calls = [];
        window.fetch = (url, opts) => {
            const path = pathOf(url);
            if (opts?.method === 'POST' && path === '/api/ingest') {
                calls.push(JSON.parse(opts.body));
                return Promise.resolve(jsonResponse(stubJob()));
            }
            if (path === '/api/jobs/captured/logs') {
                return Promise.resolve(jsonResponse({...stubJob(), logs: []}));
            }
            return fetchActual(url, opts);
        };
        await app.apiPost('/api/calibration/config', {
            calibration_root: input.custom, board_type: 'charuco', board_size: [7, 9],
            board_square_side_length: 25, board_marker_length: 18.5, board_marker_bits: 5, board_dict_number: 250
        });
        await app.switchView('step-calibrate');
        check(get('calib-rows').value === '7' && get('calib-cols').value === '9', 'Board dimensions did not round-trip');
        check(get('calib-marker-mm').value === '18.5' && get('calib-marker-bits').value === '5' &&
              get('calib-dict-num').value === '250', 'ChArUco marker settings did not round-trip');
        get('calib-source-dir').value = input.root;
        get('btn-ingest-calib-videos').click();
        await wait(() => calls.length === 1, 'Custom calibration import did not submit');
        check(calls[0].calibration_root === input.custom && calls[0].config_path === input.config,
              'Calibration import would target the wrong workspace');
    """, root=str(tmp_path), custom=str(tmp_path / "custom"), standard=str(tmp_path / "calibration"),
        config=str(tmp_path / "config.yml"))


def test_profile_editor_preserves_advanced_settings(workflow_browser):
    exercise, _ = workflow_browser
    exercise("""
        window.fetch = (url, opts) => pathOf(url).endsWith('/session-status')
            ? Promise.resolve(jsonResponse({ok: true, connected: false}))
            : fetchActual(url, opts);
        await app.apiPost('/api/compute/profiles', {profile: {
            id: 'cluster', name: 'Cluster', kind: 'hpc', host: 'cluster.invalid',
            qos: 'lab', use_control_master: false, custom_status_cmd: 'queue-status'
        }});
        await app.openComputeProfilesModal();
        get('hpc-profile-select').value = 'cluster';
        get('hpc-profile-select').dispatchEvent(new Event('change'));
        check(get('prof-id').value === 'cluster', 'Selected profile did not load');
        get('prof-name').value = 'Renamed cluster';
        get('btn-prof-save').click();
        await wait(async () => (await app.apiGet('/api/compute/profiles')).profiles
            .some(profile => profile.id === 'cluster' && profile.name === 'Renamed cluster'), 'Profile was not saved');
        const profile = (await app.apiGet('/api/compute/profiles')).profiles.find(profile => profile.id === 'cluster');
        check(profile.qos === 'lab' && !profile.use_control_master && profile.custom_status_cmd === 'queue-status',
              'Profile save dropped settings absent from the form');
    """)


def test_progress_is_partial_and_reconnect_resynchronizes_jobs(workflow_browser, tmp_path):
    exercise, _ = workflow_browser
    for name in ("trial1", "trial2"):
        write_trial(tmp_path / name, timestamps=True)
    for stage, name in (("pose-2d", "Left.h5"), ("pose-3d", "trial1.csv")):
        output = tmp_path / "trial1" / stage / "default_sv" / name
        output.parent.mkdir(parents=True)
        output.write_text("frame,nose_x,nose_y,nose_z\n0,1,2,3\n1,2,3,4\n", encoding="utf-8")
        if stage == "pose-3d":
            from tests.pose_fixtures import record_pose3d

            record_pose3d(output, next(output.parents[2].glob("*.mp4")))
    exercise("""
        await app.switchView('step-track');
        const track = document.querySelector('[data-view="step-track"]');
        const tri = document.querySelector('[data-view="step-triangulate"]');
        const ingest = document.querySelector('[data-view="step-ingest"]');
        check(track.classList.contains('is-partial') && !track.classList.contains('is-complete'),
              'One 2D output completed all selected trials');
        check(tri.classList.contains('is-partial') && !tri.classList.contains('is-complete'),
              'One 3D output completed all selected trials');
        check(!ingest.classList.contains('is-complete'), 'Timestamp file presence marked sync verified');
        const job = {id: 'background', kind: 'step:predict', profile_id: 'local',
            config_path: app.state.activeConfigPath, status: 'running'};
        app.state.jobs = [job];
        app.state.selectedJobId = null;
        let jobListRequests = 0;
        window.fetch = (url, opts) => {
            if (pathOf(url) === '/api/jobs') {
                jobListRequests++;
                return Promise.resolve(jsonResponse({jobs: [{...job, status: 'completed'}]}));
            }
            return fetchActual(url, opts);
        };
        await wait(() => window.workflowSocket?.readyState === WebSocket.OPEN, 'Initial socket did not connect');
        window.workflowSocket.close();
        await wait(() => app.state.jobs[0]?.status === 'completed', 'Reconnect left the job in running status');
        check(jobListRequests > 0, 'Reconnect only retrieved selected-job logs');
    """, record_socket=True)


def test_workflow_converts_without_editing_workspace_and_keeps_saved_result(workflow_browser, tmp_path):
    exercise, _ = workflow_browser
    write_trial(tmp_path / "trial")
    exercise("""
        await wait(() => window.workflowSocket?.readyState === WebSocket.OPEN, 'Socket did not connect');
        check(app.state.activeView === 'step-workflow', 'The workflow chooser did not open');
        const writes = [];
        window.fetch = (url, opts) => {
            const path = pathOf(url);
            if (['POST', 'PUT'].includes(opts?.method)) {
                writes.push({path, body: JSON.parse(opts.body)});
                return Promise.resolve(jsonResponse({job: {...stubJob().job, kind: 'ingest', status: 'queued'}}));
            }
            if (path === '/api/jobs/captured/logs') {
                return Promise.resolve(jsonResponse({logs: []}));
            }
            return fetchActual(url, opts);
        };
        document.querySelector('[data-workflow="convert"]').click();
        await wait(() => app.state.workflow === 'convert', 'The conversion workflow did not open');
        check(get('ingest-sync-field').classList.contains('hidden'), 'Convert-only exposed synchronization settings');
        check(get('stepper-progressbar').getAttribute('aria-valuemax') === '1', 'Progress included unrelated steps');
        const inputFolder = get('ingest-source-dir');
        inputFolder.value = input.root;
        inputFolder.dispatchEvent(new Event('input'));
        inputFolder.dispatchEvent(new Event('change'));
        await wait(() => get('raw-preview-summary').textContent.includes('1 candidate trial folder'), 'Folder did not scan');

        get('ingest-output-dir').value = input.output;
        get('btn-launch-ingest').click();
        await wait(() => writes.length === 1 && app.state.selectedJobId === 'captured', 'Conversion was not submitted');
        check(writes[0].path === '/api/ingest' && writes[0].body.convert_only &&
              writes[0].body.output_dir === input.output && !writes[0].body.smart_sync, 'Incorrect conversion request');

        window.workflowSocket.dispatchEvent(new MessageEvent('message', {data: JSON.stringify({
            type: 'job_update',
            job: {...stubJob().job, kind: 'ingest', status: 'completed', summary: {ingest_result: {
                output_dir: input.output, conversion: 'saved', audit: 'saved',
                verification: 'skipped', activation: 'skipped'
            }}}
        })}));
        await wait(() => get('ingest-result-title').textContent === 'Videos saved.', 'Saved result did not appear');
        await app.switchView('step-workflow');
        await app.switchView('step-ingest');
        check(!get('ingest-result-card').classList.contains('hidden') &&
              get('ingest-result-path').textContent === input.output, 'Saved folder was lost after navigation');
        check(get('stepper-progress-label').textContent === '1 of 1 complete', 'Conversion progress did not complete');
        check(writes.length === 1, 'Convert-only changed workspace state');
    """, record_socket=True, root=str(tmp_path), output=str(tmp_path / "converted"))


def test_track_and_train_share_cluster_jobs_and_retry_download(workflow_browser):
    exercise, _ = workflow_browser
    exercise("""
        const configPath = app.state.activeConfigPath;
        const session = {session_id: 'cluster:batch1', remote_job_id: '42', config_path: configPath,
            profile_id: 'cluster', status: 'COMPLETED', steps: ['predict'], can_pull: true};
        const memory = () => document.querySelector('#track-sessions-list .btn-sess-pull');
        let pulls = 0;
        window.fetch = (url, opts) => {
            const path = pathOf(url);
            if (path === '/api/compute/sessions') return Promise.resolve(jsonResponse({sessions: [session]}));
            if (path === '/api/hpc/backlog') return Promise.resolve(jsonResponse({runs: []}));
            if (decodeURIComponent(path) === '/api/compute/sessions/cluster:batch1/pull') {
                pulls++;
                const result = pulls === 1 ? {ok: false, error: 'Connection expired'} : {ok: true, analysis_root: '/saved'};
                return Promise.resolve(jsonResponse(result));
            }
            return fetchActual(url, opts);
        };
        await app.switchView('step-train');
        get('btn-train-refresh-sessions').click();
        await wait(() => memory() && !get('modal-cluster-jobs').classList.contains('hidden'), 'Cluster jobs did not open');
        memory().click();
        await wait(() => memory()?.textContent === 'Retry Download', 'Failed download had no retry action');
        memory().click();
        await wait(() => pulls === 2 && memory()?.textContent === 'Download Results', 'Retry did not finish');
        document.querySelector('[data-close-modal="modal-cluster-jobs"]').click();
        await app.switchView('step-track');
        get('btn-track-cluster').click();
        check(!get('track-cluster-job-type').classList.contains('hidden'), 'Cluster job type was hidden');
        document.querySelector('[data-track-mode="hpc"]').click();
        check(!get('track-hpc-pane').classList.contains('hidden'), 'Backlog mode did not open');
        get('btn-track-refresh-sessions').click();
        await wait(() => memory() && !get('modal-cluster-jobs').classList.contains('hidden'), 'Track has no shared job list');
    """)


def test_labeling_studio_click_modes_arrow_keys_pan_and_cross_frame_undo(workflow_browser, tmp_path):
    exercise, config = workflow_browser
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    cfg["bodyparts"] = ["nose", "left_paw", "right_paw"]
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    write_trial(tmp_path / "trial")

    exercise("""
        await app.apiPost('/api/annotator/extract', {frame_selection: 'uniform', num_frames: 3});
        await app.switchView('step-label');
        await wait(() => get('ann-multicam-grid').querySelector('canvas') &&
                         document.querySelectorAll('#ann-bp-palette .bp-item').length > 0 &&
                         get('ann-dirty-badge').textContent === 'Saved',
                   'Labeling canvas and palette did not finish loading');
        await new Promise(resolve => setTimeout(resolve, 30));

        check(get('ann-click-mode').value === 'next_label', 'Default click mode must be next_label');
        check(get('btn-ann-undo').disabled, 'Undo button should start disabled');

        const canvas = get('ann-multicam-grid').querySelector('canvas');
        const rect = canvas.getBoundingClientRect();

        // 1. Middle-mouse pan prevents browser page autoscroll and applies is-panning cursor state.
        const midDown = new MouseEvent('mousedown', {
            button: 1, clientX: rect.left + 12, clientY: rect.top + 12, bubbles: true, cancelable: true
        });
        canvas.dispatchEvent(midDown);
        check(midDown.defaultPrevented, 'Middle-mouse mousedown did not prevent browser autoscroll');
        check(canvas.classList.contains('is-panning'), 'Panning cursor class was not added');
        window.dispatchEvent(new MouseEvent('mouseup', {button: 1, bubbles: true}));
        check(!canvas.classList.contains('is-panning'), 'Panning cursor class was not cleared on mouseup');
        const auxEvt = new MouseEvent('auxclick', {button: 1, bubbles: true, cancelable: true});
        canvas.dispatchEvent(auxEvt);
        check(auxEvt.defaultPrevented, 'Middle-mouse auxclick did not prevent browser autoscroll');

        // 2. Wheel zoom zooms toward cursor and reset restores 1.0x.
        const wheelEvt = new WheelEvent('wheel', {
            deltaY: -120, clientX: rect.left + rect.width * 0.5, clientY: rect.top + rect.height * 0.5, bubbles: true, cancelable: true
        });
        canvas.dispatchEvent(wheelEvt);
        canvas.dispatchEvent(new MouseEvent('mousemove', {
            clientX: rect.left + rect.width * 0.5, clientY: rect.top + rect.height * 0.5, bubbles: true
        }));
        check(wheelEvt.defaultPrevented && get('cam-coords-Left').textContent.includes('1.1x'),
              'Wheel zoom did not apply: ' + get('cam-coords-Left').textContent);
        get('btn-ann-reset-view').click();
        canvas.dispatchEvent(new MouseEvent('mousemove', {
            clientX: rect.left + rect.width * 0.5, clientY: rect.top + rect.height * 0.5, bubbles: true
        }));
        check(get('cam-coords-Left').textContent.includes('1.0x'), 'Zoom reset failed');

        // 3. Default Next Label on Click advances nose -> left_paw -> right_paw.
        const activeBpText = () => document.querySelector('#ann-bp-palette .bp-item.active')?.textContent || '';
        check(activeBpText().includes('nose'), 'Initial active keypoint was not nose');
        canvas.dispatchEvent(new MouseEvent('mousedown', {
            button: 0, clientX: rect.left + rect.width * 0.25, clientY: rect.top + rect.height * 0.25, bubbles: true
        }));
        check(activeBpText().includes('left_paw'), 'Next Label on Click did not advance to left_paw');
        check(!get('btn-ann-undo').disabled, 'Undo button did not enable after point placement');

        canvas.dispatchEvent(new MouseEvent('mousedown', {
            button: 0, clientX: rect.left + rect.width * 0.5, clientY: rect.top + rect.height * 0.5, bubbles: true
        }));
        check(activeBpText().includes('right_paw'), 'Next Label on Click did not advance to right_paw');

        // 4. Ctrl+Z undo and Ctrl+Y redo on current frame.
        window.dispatchEvent(new KeyboardEvent('keydown', {key: 'z', ctrlKey: true, bubbles: true, cancelable: true}));
        check(activeBpText().includes('left_paw'), 'Ctrl+Z did not restore left_paw as active keypoint');
        window.dispatchEvent(new KeyboardEvent('keydown', {key: 'y', ctrlKey: true, bubbles: true, cancelable: true}));
        check(activeBpText().includes('right_paw'), 'Ctrl+Y did not redo left_paw placement');

        // 5. ArrowRight / ArrowLeft navigate frames while preserving toolbar controls.
        const firstCounter = get('ann-frame-counter').textContent;
        window.dispatchEvent(new KeyboardEvent('keydown', {key: 'ArrowRight', bubbles: true, cancelable: true}));
        await wait(() => get('ann-frame-counter').textContent !== firstCounter, 'ArrowRight did not advance frame');
        window.dispatchEvent(new KeyboardEvent('keydown', {key: 'ArrowLeft', bubbles: true, cancelable: true}));
        await wait(() => get('ann-frame-counter').textContent === firstCounter, 'ArrowLeft did not return to previous frame');

        // 6. Next Frame on Click locks keypoint across frames, auto-saves, and supports cross-frame Ctrl+Z undo.
        get('ann-click-mode').value = 'next_frame';
        get('ann-click-mode').dispatchEvent(new Event('change'));
        document.querySelectorAll('#ann-bp-palette .bp-item')[2].click();
        check(activeBpText().includes('right_paw'), 'Could not select right_paw');

        const freshCanvas = get('ann-multicam-grid').querySelector('canvas');
        const freshRect = freshCanvas.getBoundingClientRect();
        const firstFrameName = get('ann-frame-select').selectedOptions[0].textContent;
        freshCanvas.dispatchEvent(new MouseEvent('mousedown', {
            button: 0, clientX: freshRect.left + freshRect.width * 0.75, clientY: freshRect.top + freshRect.height * 0.75, bubbles: true
        }));
        await wait(() => get('ann-frame-counter').textContent !== firstCounter, 'Next Frame on Click did not advance to next frame');
        check(activeBpText().includes('right_paw'), 'Next Frame on Click changed locked keypoint');

        // Cross-frame Ctrl+Z steps back to frame 1, clears right_paw, and saves the reverted frame to disk.
        window.dispatchEvent(new KeyboardEvent('keydown', {key: 'z', ctrlKey: true, bubbles: true, cancelable: true}));
        await wait(() => get('ann-frame-counter').textContent === firstCounter && get('ann-dirty-badge').textContent === 'Saved',
                   'Cross-frame Ctrl+Z did not step back and persist reverted frame');
        const reloaded = await app.apiGet('/api/annotator/frame?' + new URLSearchParams({
            session_id: get('ann-session-select').value,
            frame_name: firstFrameName,
        }));
        check(reloaded.cameras.Left.keypoints.right_paw.x === null, 'Cross-frame undo did not revert right_paw on disk');
        check(Number.isFinite(reloaded.cameras.Left.keypoints.nose.x), 'Cross-frame undo disturbed earlier keypoints');
    """)


def test_labeling_studio_empty_extract_boundary_save_right_click_undo_and_outlier_filter(workflow_browser, tmp_path):
    exercise, config = workflow_browser
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    cfg["bodyparts"] = ["nose", "left_paw"]
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    write_trial(tmp_path / "trial")

    exercise("""
        // 1. Extract directly from the empty-state UI and verify immediate save works without switching views
        await app.switchView('step-label');
        await wait(() => !get('ann-empty-state').classList.contains('hidden'), 'Empty state was not shown');
        get('ann-empty-num-frames').value = '2';
        get('ann-empty-mode').value = 'uniform';
        get('btn-ann-empty-extract').click();
        await wait(() => get('ann-multicam-grid').querySelector('canvas') &&
                         get('ann-dirty-badge').textContent === 'Saved',
                   'Empty-state extraction did not load studio canvas');
        await new Promise(resolve => setTimeout(resolve, 40));

        // 2. Right-click occlusion in next_frame mode records undo on frame 1 before advancing to frame 2
        get('ann-click-mode').value = 'stay';
        get('ann-click-mode').dispatchEvent(new Event('change'));
        const c1 = get('ann-multicam-grid').querySelector('canvas');
        const r1 = c1.getBoundingClientRect();
        c1.dispatchEvent(new MouseEvent('mousedown', {
            button: 0, clientX: r1.left + r1.width * 0.4, clientY: r1.top + r1.height * 0.4, bubbles: true
        }));
        check(get('ann-dirty-badge').textContent === 'Unsaved', 'Initial point placement did not mark dirty');

        get('ann-click-mode').value = 'next_frame';
        get('ann-click-mode').dispatchEvent(new Event('change'));
        c1.dispatchEvent(new MouseEvent('mousedown', {
            button: 2, clientX: r1.left + r1.width * 0.4, clientY: r1.top + r1.height * 0.4, bubbles: true, cancelable: true
        }));
        await wait(() => get('ann-frame-counter').textContent.includes('2 / 2'), 'Right-click in next_frame did not advance');

        // Undo restores the coordinate on frame 1 (not frame 2)
        window.dispatchEvent(new KeyboardEvent('keydown', {key: 'z', ctrlKey: true, bubbles: true, cancelable: true}));
        await wait(() => get('ann-frame-counter').textContent.includes('1 / 2') &&
                         get('ann-dirty-badge').textContent === 'Saved',
                   'Right-click cross-frame undo did not return to frame 1 and save');

        // 3. Boundary last-frame edit auto-saves on ArrowRight
        window.dispatchEvent(new KeyboardEvent('keydown', {key: 'ArrowRight', bubbles: true, cancelable: true}));
        await wait(() => get('ann-frame-counter').textContent.includes('2 / 2'), 'Did not reach frame 2 / 2');
        await new Promise(resolve => setTimeout(resolve, 30));
        get('ann-click-mode').value = 'stay';
        get('ann-click-mode').dispatchEvent(new Event('change'));
        const c2 = get('ann-multicam-grid').querySelector('canvas');
        const r2 = c2.getBoundingClientRect();
        c2.dispatchEvent(new MouseEvent('mousedown', {
            button: 0, clientX: r2.left + r2.width * 0.5, clientY: r2.top + r2.height * 0.5, bubbles: true
        }));
        check(get('ann-dirty-badge').textContent === 'Unsaved', 'Last-frame click did not mark dirty');
        window.dispatchEvent(new KeyboardEvent('keydown', {key: 'ArrowRight', bubbles: true, cancelable: true}));
        await wait(() => get('ann-dirty-badge').textContent === 'Saved', 'ArrowRight on last frame did not auto-save');

        // 4. Switching to outliers filter and pressing Ctrl+Z unfolds back to All Sessions without locking UI navigation
        get('ann-session-filter').value = 'outliers';
        get('ann-session-filter').dispatchEvent(new Event('change'));
        await new Promise(resolve => setTimeout(resolve, 50));
        window.dispatchEvent(new KeyboardEvent('keydown', {key: 'z', ctrlKey: true, bubbles: true, cancelable: true}));
        await wait(() => get('ann-session-filter').value === 'all' &&
                         get('ann-dirty-badge').textContent === 'Saved',
                   'Undo under outlier filter did not restore session cleanly');
        await app.switchView('step-setup');
        check(app.state.activeView === 'step-setup', 'Navigation out of Step 3 remained locked');
    """)


def test_labeling_studio_loop_first_last_single_camera_fast_cache_and_auto_console(workflow_browser, tmp_path):
    exercise, config = workflow_browser
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    cfg["bodyparts"] = ["nose", "paw"]
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    write_trial(tmp_path / "trial")

    exercise("""
        await app.apiPost('/api/annotator/extract', {frame_selection: 'uniform', num_frames: 4});
        let singleFrameGetCalls = 0;
        window.fetch = (url, opts) => {
            const path = pathOf(url);
            if ((!opts || !opts.method || opts.method === 'GET') && path === '/api/annotator/frame') {
                singleFrameGetCalls++;
            }
            if (opts?.method === 'POST' && path === '/api/annotator/build-lp') {
                return Promise.resolve(jsonResponse({job: {id: 'captured', kind: 'step:build-lp', status: 'running', config_path: app.state.activeConfigPath}}));
            }
            if (path === '/api/jobs/captured/logs') {
                return Promise.resolve(jsonResponse({
                    job: {id: 'captured', kind: 'step:build-lp', status: 'running', config_path: app.state.activeConfigPath},
                    logs: [{seq: 1, line: 'Building LP dataset...'}]
                }));
            }
            return fetchActual(url, opts);
        };

        await app.switchView('step-label');
        await wait(() => get('ann-multicam-grid').querySelector('canvas') &&
                         get('ann-frame-counter').textContent === '1 / 4' &&
                         get('ann-dirty-badge').textContent === 'Saved',
                   'Labeling studio did not finish initial preload');
        await new Promise(resolve => setTimeout(resolve, 30));

        const initialCanvas = get('ann-multicam-grid').querySelector('canvas[data-cam="Left"]');
        check(Boolean(initialCanvas), 'Left camera canvas missing');

        // 1. >> jumps directly to last frame (4 / 4), > loops to first frame (1 / 4),
        //    < loops back to last frame (4 / 4), and << jumps to first frame (1 / 4)
        //    with zero per-frame GET /api/annotator/frame round-trips and persistent <canvas> reuse.
        get('btn-ann-last').click();
        await wait(() => get('ann-frame-counter').textContent === '4 / 4', '>> did not jump to last frame');

        get('btn-ann-next').click();
        await wait(() => get('ann-frame-counter').textContent === '1 / 4', 'Next on last frame did not loop to first frame');

        get('btn-ann-prev').click();
        await wait(() => get('ann-frame-counter').textContent === '4 / 4', 'Prev on first frame did not loop to last frame');

        get('btn-ann-first').click();
        await wait(() => get('ann-frame-counter').textContent === '1 / 4', '<< did not jump to first frame');

        check(singleFrameGetCalls === 0, 'Preloaded session still issued per-frame GET /api/annotator/frame calls: ' + singleFrameGetCalls);
        check(get('ann-multicam-grid').querySelector('canvas[data-cam="Left"]') === initialCanvas,
              'Frame cycling destroyed and recreated <canvas> DOM elements');

        // 2. Next Frame on Click on the last frame (4 / 4) saves and loops back to frame 1 / 4.
        get('btn-ann-last').click();
        await wait(() => get('ann-frame-counter').textContent === '4 / 4', 'Could not jump to frame 4 / 4');
        get('ann-click-mode').value = 'next_frame';
        get('ann-click-mode').dispatchEvent(new Event('change'));
        const leftRect = initialCanvas.getBoundingClientRect();
        initialCanvas.dispatchEvent(new MouseEvent('mousedown', {
            button: 0, clientX: leftRect.left + leftRect.width * 0.35, clientY: leftRect.top + leftRect.height * 0.35, bubbles: true
        }));
        await wait(() => get('ann-frame-counter').textContent === '1 / 4' &&
                         get('ann-dirty-badge').textContent === 'Saved',
                   'Next Frame on Click on last frame did not save and loop to 1 / 4');

        // 3. Single-camera view mode displays only the chosen camera and preserves hidden cameras' labels on save.
        const viewSel = get('ann-camera-view-select');
        viewSel.value = 'Right';
        viewSel.dispatchEvent(new Event('change'));
        const leftCard = get('ann-multicam-grid').querySelector('canvas[data-cam="Left"]').closest('.cam-canvas-card');
        const rightCanvas = get('ann-multicam-grid').querySelector('canvas[data-cam="Right"]');
        const rightCard = rightCanvas.closest('.cam-canvas-card');
        check(get('ann-multicam-grid').classList.contains('single-camera-view'), 'single-camera-view class was not toggled');
        check(leftCard.classList.contains('hidden') && !rightCard.classList.contains('hidden'),
              'Single-camera view did not hide non-selected camera card');

        get('btn-ann-last').click();
        await wait(() => get('ann-frame-counter').textContent === '4 / 4', 'Could not return to 4 / 4 in single-camera view');
        get('ann-click-mode').value = 'stay';
        get('ann-click-mode').dispatchEvent(new Event('change'));
        const rightRect = rightCanvas.getBoundingClientRect();
        rightCanvas.dispatchEvent(new MouseEvent('mousedown', {
            button: 0, clientX: rightRect.left + rightRect.width * 0.6, clientY: rightRect.top + rightRect.height * 0.6, bubbles: true
        }));
        get('btn-ann-save').click();
        await wait(() => get('ann-dirty-badge').textContent === 'Saved', 'Single-camera save did not finish');

        const lastFrameName = get('ann-frame-select').options[3].textContent;
        const verifyDisk = await fetchActual('/api/annotator/frame?' + new URLSearchParams({
            config_path: app.state.activeConfigPath,
            session_id: get('ann-session-select').value,
            frame_name: lastFrameName,
        })).then(r => r.json());
        check(Number.isFinite(verifyDisk.cameras.Left.keypoints.nose.x) &&
              Number.isFinite(verifyDisk.cameras.Right.keypoints.nose.x),
              'Saving in single-camera view lost hidden camera annotations');

        viewSel.value = '__all__';
        viewSel.dispatchEvent(new Event('change'));
        check(!leftCard.classList.contains('hidden') && !rightCard.classList.contains('hidden'),
              'All Cameras option did not restore all camera cards');

        // 4. Starting a background process automatically pops the Console drawer from below and streams output.
        app.closeConsoleDrawer();
        check(get('console-drawer').classList.contains('hidden'), 'Console drawer did not close');
        get('btn-ann-build-lp').click();
        await wait(() => !get('console-drawer').classList.contains('hidden') &&
                         document.body.classList.contains('console-drawer-open') &&
                         get('terminal-output').textContent.includes('Building LP dataset...'),
                   'Starting a background process did not automatically open Console drawer with live output');
    """)


def test_labeling_studio_trial_subset_selection_and_unified_multi_trial_queue(workflow_browser, tmp_path):
    exercise, config = workflow_browser
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    cfg["bodyparts"] = ["nose", "paw"]
    cfg["paths"]["selected_trials"] = ["trial_a", "trial_b", "trial_c"]
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    for tname in ("trial_a", "trial_b", "trial_c", "trial_bad"):
        write_trial(tmp_path / tname)
    (tmp_path / "trial_bad" / ".preflight_failed").write_text("Clock drift > 2.0 ms\n", encoding="utf-8")

    exercise("""
        await app.switchView('step-label');
        await wait(() => !get('ann-empty-state').classList.contains('hidden') &&
                         !get('ann-empty-trials-section').classList.contains('hidden'),
                   'Empty-state training trial subset picker did not appear');

        const emptyCbs = [...document.querySelectorAll('.ann-empty-trial-cb')];
        check(emptyCbs.length === 4, 'Expected 4 discovered trials in picker, got ' + emptyCbs.length);
        const badCb = emptyCbs.find(cb => cb.dataset.relPath === 'trial_bad');
        check(badCb && badCb.disabled && !badCb.checked, 'Failed trial must be disabled and unchecked');
        check(get('ann-empty-trials-badge').textContent.includes('3 of 3'),
              'Initial verified badge mismatch: ' + get('ann-empty-trials-badge').textContent);

        // 1. Uncheck trial_b so only trial_a and trial_c are sampled for training (2 frames each = 4 total)
        const bCb = emptyCbs.find(cb => cb.dataset.relPath === 'trial_b');
        bCb.checked = false;
        bCb.dispatchEvent(new Event('change'));
        check(get('ann-empty-trials-badge').textContent.includes('2 of 3'),
              'Badge did not update after unchecking trial_b');

        get('ann-empty-num-frames').value = '4';
        get('ann-empty-mode').value = 'uniform';
        get('btn-ann-empty-extract').click();

        await wait(() => get('ann-multicam-grid').querySelector('canvas') &&
                         get('ann-session-select').value === '__all__' &&
                         get('ann-frame-counter').textContent === '1 / 4' &&
                         get('ann-dirty-badge').textContent === 'Saved',
                   'Unified multi-trial labeling queue did not open across all selected trials');
        await new Promise(resolve => setTimeout(resolve, 40));

        // Verify Step 5 tracking trials remain untouched while annotation.labeling_trials stores the 2-trial subset
        const cfgSnap = await app.getWorkspaceConfig();
        check(JSON.stringify(cfgSnap.config.paths.selected_trials) === '["trial_a","trial_b","trial_c"]',
              'Extracting a training subset overwrote Step 5 paths.selected_trials');
        check(JSON.stringify(cfgSnap.config.annotation.labeling_trials) === '["trial_a","trial_c"]',
              'Training subset was not persisted to annotation.labeling_trials');

        check(get('ann-active-trial-badge').textContent === 'Trial: trial_a',
              'Active trial badge did not show trial_a on frame 1 / 4');
        check(get('ann-frame-select').options.length === 4 &&
              get('ann-frame-select').options[0].textContent.startsWith('trial_a / ') &&
              get('ann-frame-select').options[2].textContent.startsWith('trial_c / '),
              'Unified frame dropdown did not list frames from both trial_a and trial_c');

        // 2. Step to frame 2 / 4 (last frame of trial_a), click in Next Frame on Click mode -> crosses into trial_c (3 / 4)!
        get('btn-ann-next').click();
        await wait(() => get('ann-frame-counter').textContent === '2 / 4', 'Did not advance to 2 / 4');
        const trialALastFrame = get('ann-frame-select').selectedOptions[0].dataset.frameName;

        get('ann-click-mode').value = 'next_frame';
        get('ann-click-mode').dispatchEvent(new Event('change'));
        const canvas = get('ann-multicam-grid').querySelector('canvas[data-cam="Left"]');
        const rect = canvas.getBoundingClientRect();
        canvas.dispatchEvent(new MouseEvent('mousedown', {
            button: 0, clientX: rect.left + rect.width * 0.35, clientY: rect.top + rect.height * 0.35, bubbles: true
        }));

        await wait(() => get('ann-frame-counter').textContent === '3 / 4' &&
                         get('ann-active-trial-badge').textContent === 'Trial: trial_c' &&
                         get('ann-dirty-badge').textContent === 'Saved',
                   'Next Frame on Click did not cross from trial_a into trial_c');

        // 3. Advance to 4 / 4 (last frame of trial_c), place keypoint -> wraps cleanly back to 1 / 4 (trial_a)!
        get('btn-ann-next').click();
        await wait(() => get('ann-frame-counter').textContent === '4 / 4', 'Did not advance to 4 / 4');
        const trialCLastFrame = get('ann-frame-select').selectedOptions[0].dataset.frameName;
        canvas.dispatchEvent(new MouseEvent('mousedown', {
            button: 0, clientX: rect.left + rect.width * 0.65, clientY: rect.top + rect.height * 0.65, bubbles: true
        }));
        await wait(() => get('ann-frame-counter').textContent === '1 / 4' &&
                         get('ann-active-trial-badge').textContent === 'Trial: trial_a' &&
                         get('ann-dirty-badge').textContent === 'Saved',
                   'Next Frame on Click on last frame of trial_c did not loop back to 1 / 4 in trial_a');

        // Verify both trial_a and trial_c persisted their respective annotations on disk
        const diskA = await fetchActual('/api/annotator/frame?' + new URLSearchParams({
            config_path: app.state.activeConfigPath, session_id: 'trial_a', frame_name: trialALastFrame
        })).then(r => r.json());
        const diskC = await fetchActual('/api/annotator/frame?' + new URLSearchParams({
            config_path: app.state.activeConfigPath, session_id: 'trial_c', frame_name: trialCLastFrame
        })).then(r => r.json());
        check(Number.isFinite(diskA.cameras.Left.keypoints.nose.x) &&
              Number.isFinite(diskC.cameras.Left.keypoints.nose.x),
              'Cross-trial annotations were not saved to their respective trial sessions');

        // 4. Cross-trial Ctrl+Z twice steps back 1/4 -> 4/4 (trial_c) -> 2/4 (trial_a) while keeping __all__ scope active!
        window.dispatchEvent(new KeyboardEvent('keydown', {key: 'z', ctrlKey: true, bubbles: true, cancelable: true}));
        await wait(() => get('ann-frame-counter').textContent === '4 / 4' &&
                         get('ann-active-trial-badge').textContent === 'Trial: trial_c' &&
                         get('ann-dirty-badge').textContent === 'Saved',
                   'First cross-trial Ctrl+Z did not return to trial_c 4 / 4');
        window.dispatchEvent(new KeyboardEvent('keydown', {key: 'z', ctrlKey: true, bubbles: true, cancelable: true}));
        await wait(() => get('ann-frame-counter').textContent === '2 / 4' &&
                         get('ann-active-trial-badge').textContent === 'Trial: trial_a' &&
                         get('ann-session-select').value === '__all__' &&
                         get('ann-dirty-badge').textContent === 'Saved',
                   'Second cross-trial Ctrl+Z did not return to trial_a 2 / 4 in __all__ scope');

        // 5. Filtering active training trials inside the studio disclosure narrows the unified queue immediately
        const studioCbs = [...document.querySelectorAll('.ann-studio-trial-cb')];
        const cStudioCb = studioCbs.find(cb => cb.dataset.relPath === 'trial_c');
        cStudioCb.checked = false;
        cStudioCb.dispatchEvent(new Event('change'));
        get('btn-ann-apply-trials').click();
        await wait(() => get('ann-frame-counter').textContent === '1 / 2' &&
                         get('ann-session-select').value === 'trial_a' &&
                         !get('btn-ann-apply-trials').disabled,
                   'Applying 1-trial subset did not narrow labeling queue to trial_a');

        // 6. Checking unextracted trial_b in Training Trials + Apply Trial Subset auto-extracts trial_b into concatenated queue!
        const bStudioCb = [...document.querySelectorAll('.ann-studio-trial-cb')].find(cb => cb.dataset.relPath === 'trial_b');
        bStudioCb.checked = true;
        bStudioCb.dispatchEvent(new Event('change'));
        get('btn-ann-apply-trials').click();
        await wait(() => get('ann-session-select').value === '__all__' &&
                         get('ann-frame-counter').textContent === '1 / 4' &&
                         Array.from(get('ann-frame-select').options).some(o => o.textContent.startsWith('trial_b / ')),
                   'Checking unextracted trial_b and clicking Apply Trial Subset did not auto-extract and concatenate trial_b');
    """)


def test_annotator_unlabeled_concatenated_cycling_and_prerequisite_gates(workflow_browser, tmp_path):
    exercise, _ = workflow_browser

    # Before importing any trials, verify prerequisite gates across Steps 2..8 AND non-linear exceptions
    exercise("""
        // Step 2: Verify Sync and SSIM disabled when 0 trials exist
        await app.switchView('step-ingest');
        check(get('btn-verify-sync').disabled && get('btn-ingest-ssim').disabled,
              'Verify Sync / SSIM must be disabled when 0 trials exist');

        // Step 3: Extract Frames disabled when 0 trials exist
        await app.switchView('step-label');
        check(get('btn-ann-empty-extract').disabled,
              'Extract Frames must be disabled before importing trials');
        check(get('btn-ann-empty-extract').title.includes('Step 2'),
              'Disabled Extract Frames tooltip did not explain missing Step 2 trials: ' + get('btn-ann-empty-extract').title);

        // Step 4: Local Train disabled without labeled frames, while Cluster Train without local upload unlocks when remote server exists
        await app.apiPost('/api/compute/profiles', {profile: {
            id: 'gpu-box', name: 'Lab GPU', kind: 'ssh', host: 'gpu.invalid', user: 'tester'
        }});
        await app.switchView('step-train');
        check(get('btn-run-train').disabled && get('btn-train-rebuild-lp').disabled,
              'Local training must be disabled when 0 frames are labeled');
        document.querySelector('[data-train-runon="remote"]').click();
        check(get('btn-run-train').disabled,
              'Remote training with Upload local training inputs checked must remain disabled without local labels');
        get('train-sync-before').checked = false;
        get('train-sync-before').dispatchEvent(new Event('change'));
        check(!get('btn-run-train').disabled,
              'Remote training without local upload must be allowed when dataset already lives on cluster');
        document.querySelector('[data-train-runon="local"]').click();

        // Step 5: Local Track disabled without trials/checkpoint, while Cluster One Job without local sync unlocks
        await app.switchView('step-track');
        check(get('btn-run-track-sequence').disabled &&
              document.querySelector('[data-track-substep="predict"]').disabled &&
              document.querySelector('[data-track-substep="eks"]').disabled &&
              document.querySelector('[data-track-substep="eks2anipose"]').disabled &&
              document.querySelector('[data-track-substep="label-videos"]').disabled,
              'Local tracking actions must be disabled without trials and trained model');
        get('btn-track-cluster').click();
        get('track-session-sync').checked = false;
        get('track-session-sync').dispatchEvent(new Event('change'));
        check(!get('btn-submit-detached-track').disabled,
              'Remote detached tracking without local upload must stay available for cluster-resident trials/models');
        document.querySelectorAll('.track-remote-step-cb').forEach(cb => {
            cb.checked = false;
            cb.dispatchEvent(new Event('change'));
        });
        check(get('btn-submit-detached-track').disabled,
              'Remote detached tracking must disable when 0 remote steps are checked');

        // Step 6: Board save & video import work independently right after Step 1, while Calibrate Cameras waits for calibration videos
        await app.switchView('step-calibrate');
        check(!get('btn-write-calib-toml').disabled && !get('btn-ingest-calib-videos').disabled,
              'Step 6 board config and video import must be accessible right after Step 1');
        check(get('btn-run-calibrate').disabled,
              'Calibrate Cameras must be disabled before calibration videos exist');

        // Step 7 & Step 8: Triangulate, Static Plots, Export, Evaluate, SSIM disabled on empty workspace
        await app.switchView('step-triangulate');
        check(get('btn-run-triangulate').disabled && get('btn-run-static-plots-only').disabled,
              'Step 7 actions must be disabled before calibration and 2D/3D artifacts exist');
        await app.switchView('step-export');
        check(get('btn-export-avialsync').disabled &&
              get('btn-run-evaluate').disabled &&
              get('btn-run-ssim').disabled,
              'Step 8 actions must be disabled before 3D trajectories / trials exist');
    """)

    # Seed 2 trials and test concatenated unlabeled-only cycling + Prepare Training Dataset gate unlock
    write_trial(tmp_path / "trial_1", timestamps=True)
    write_trial(tmp_path / "trial_2", timestamps=True)

    exercise("""
        await app.refreshPipelineStatus();
        await app.switchView('step-label');
        await wait(() => !get('btn-ann-empty-extract').disabled, 'Extract Frames did not unlock after trials arrived');

        get('ann-empty-num-frames').value = '4';
        get('ann-empty-mode').value = 'uniform';
        get('btn-ann-empty-extract').click();

        await wait(() => get('ann-multicam-grid').querySelector('canvas') &&
                         get('ann-session-select').value === '__all__' &&
                         get('ann-frame-counter').textContent === '1 / 4',
                   'Concatenated 2-trial queue did not load');
        await new Promise(resolve => setTimeout(resolve, 40));

        // Prepare Training Dataset & Extract Outliers must be disabled when 0 frames are labeled and 0 predictions exist
        check(get('btn-ann-build-lp').disabled,
              'Prepare Training Dataset must be disabled when 0 frames are labeled');
        check(get('btn-ann-outliers').disabled,
              'Extract Outlier Frames must be disabled when 0 predictions exist');

        // Place keypoints on BOTH Left and Right cameras of frame 1 / 4 (trial_1 first frame) so it is fully labeled
        for (const camName of ['Left', 'Right']) {
            const c = get('ann-multicam-grid').querySelector(`canvas[data-cam="${camName}"]`);
            const r = c.getBoundingClientRect();
            c.dispatchEvent(new MouseEvent('mousedown', {
                button: 0, clientX: r.left + r.width * 0.5, clientY: r.top + r.height * 0.5, bubbles: true
            }));
        }
        // As soon as a point is placed (dirty=true), Prepare Training Dataset unlocks!
        check(!get('btn-ann-build-lp').disabled,
              'Prepare Training Dataset did not unlock after placing first keypoint');

        get('btn-ann-save').click();
        await wait(() => get('ann-dirty-badge').textContent === 'Saved', 'Frame 1 save did not finish');

        // Top Trials dropdown now offers Needs Labeling (3 frames across selected trials)
        const unlOpt = Array.from(get('ann-session-select').options).find(o => o.value === '__unlabeled__');
        check(unlOpt && unlOpt.textContent.includes('3 frames'),
              'Needs Labeling option did not appear with 3 remaining frames: ' +
              Array.from(get('ann-session-select').options).map(o => o.textContent).join(' | '));

        get('ann-session-select').value = '__unlabeled__';
        get('ann-session-select').dispatchEvent(new Event('change'));
        await wait(() => get('ann-frame-counter').textContent === '1 / 3',
                   'Selecting Needs Labeling did not filter concatenated queue to 3 remaining unlabeled frames');

        // Label frame 1 / 3 and advance to next frame -> must NOT skip frame 2 / 3!
        const secondFrameLabelBefore = get('ann-frame-select').options[1].textContent;
        for (const camName of ['Left', 'Right']) {
            const c = get('ann-multicam-grid').querySelector(`canvas[data-cam="${camName}"]`);
            const r = c.getBoundingClientRect();
            c.dispatchEvent(new MouseEvent('mousedown', {
                button: 0, clientX: r.left + r.width * 0.4, clientY: r.top + r.height * 0.4, bubbles: true
            }));
        }
        get('btn-ann-next').click();
        await wait(() => get('ann-frame-counter').textContent === '2 / 3' &&
                         get('ann-dirty-badge').textContent === 'Saved',
                   'Did not advance cleanly to 2 / 3 in unlabeled queue');
        check(get('ann-frame-select').selectedOptions[0].textContent === secondFrameLabelBefore,
              'Stepping next in Needs Labeling skipped an unlabeled frame after saving');

        // Verify standalone Convert Videos Only works even when no workspace is open
        await app.switchView('step-workflow');
        app.state.activeConfigPath = null;
        app.state.configSnapshot = null;
        app.state.pipelineStatus = null;
        app.updateStepperAndProgress();
        document.querySelector('[data-workflow="convert"]').click();
        await wait(() => app.state.activeView === 'step-ingest', 'Did not switch to standalone convert view');
        check(!get('btn-launch-ingest').disabled,
              'Standalone Convert Videos button must stay enabled even without an open workspace');
    """)


def test_scrollable_sidebars_and_screenshot_full_expansion_mode(workflow_browser, tmp_path):
    exercise, config = workflow_browser
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    # Configure 18 keypoints and 8 trials so the sidebar, keypoint palette, and trial list all overflow
    cfg["bodyparts"] = [f"kp_{idx:02d}" for idx in range(18)]
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    for idx in range(8):
        write_trial(tmp_path / f"trial_{idx:02d}", timestamps=True)

    exercise("""
        await app.refreshPipelineStatus();
        await app.switchView('step-label');
        await wait(() => !get('btn-ann-empty-extract').disabled, 'Extract button did not enable');

        // Empty-state trial list must bound height and scroll vertically when 8 trials are listed
        const emptyList = get('ann-empty-trials-list');
        check(getComputedStyle(emptyList).overflowY === 'auto', 'Empty trial list must have overflow-y: auto');
        check(emptyList.scrollHeight > emptyList.clientHeight,
              'Empty trial list with 8 trials should scroll inside a bounded max-height');

        get('ann-empty-num-frames').value = '16';
        get('ann-empty-mode').value = 'uniform';
        get('btn-ann-empty-extract').click();

        await wait(() => get('ann-multicam-grid').querySelector('canvas'), 'Studio canvases did not mount');
        document.querySelectorAll('#ann-studio-state details.hig-disclosure').forEach(d => { d.open = true; });
        await new Promise(resolve => setTimeout(resolve, 50));

        const sidebar = document.querySelector('.annotator-sidebar');
        const palette = get('ann-bp-palette');
        const studioList = get('ann-studio-trials-list');
        check(sidebar && getComputedStyle(sidebar).overflowY === 'auto', 'Annotator sidebar must scroll independently');
        check(sidebar.scrollHeight > sidebar.clientHeight,
              'Annotator sidebar with 18 keypoints and all 4 disclosures open must bound height and scroll');
        check(palette.scrollHeight > palette.clientHeight,
              'Keypoint palette with 18 keypoints must scroll inside bounded max-height');
        check(studioList.scrollHeight > studioList.clientHeight,
              'Studio training trials list with 8 trials must scroll inside bounded max-height');

        // Selecting keypoint #18 via keyboard/ArrowUp scrolls it into view inside the palette automatically
        window.dispatchEvent(new KeyboardEvent('keydown', {key: 'ArrowUp', bubbles: true, cancelable: true}));
        await wait(() => palette.scrollTop > 0, 'Active keypoint at end of 18-keypoint list did not auto-scroll into view');

        // Enabling screenshot-capture-mode unclamps all scrollable containers so zero controls are clipped
        document.documentElement.classList.add('screenshot-capture-mode');
        await new Promise(resolve => setTimeout(resolve, 40));
        check(sidebar.scrollHeight <= sidebar.clientHeight + 2 &&
              palette.scrollHeight <= palette.clientHeight + 2 &&
              studioList.scrollHeight <= studioList.clientHeight + 2,
              'screenshot-capture-mode left an inner container clipped');
        document.documentElement.classList.remove('screenshot-capture-mode');
    """)





