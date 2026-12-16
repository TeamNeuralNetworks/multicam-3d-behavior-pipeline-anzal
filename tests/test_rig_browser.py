import asyncio
import json
import threading
import time
from urllib.request import urlopen

import pytest
import uvicorn

from behavior_pipeline.web.app import create_app
from scripts.generate_ui_screenshots import CdpBrowserSession, _find_free_port, discover_browser_executable


def test_skeleton_and_folder_selection_survive_saving_and_switching_views(tmp_path):
    browser_bin = discover_browser_executable()
    if not browser_bin:
        pytest.skip("Chromium, Chrome or Edge is required for this browser test.")

    working = tmp_path / "new run"
    raw_dir = working / "raw files"
    raw_dir.mkdir(parents=True)
    import cv2
    import numpy as np
    writer = cv2.VideoWriter(str(raw_dir / "SideCam.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (320, 160))
    assert writer.isOpened()
    writer.write(np.full((160, 320, 3), 90, dtype=np.uint8))
    writer.release()
    app = create_app(db_path=tmp_path / "browser.db")
    port = _find_free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"

    async def verify():
        async with CdpBrowserSession(browser_bin, 1360, 900, 1) as browser:
            await browser.goto(base_url)
            await browser.evaluate("""
                (async (root) => {
                    const app = await import('/static/app.js');
                    const get = (id) => document.getElementById(id);
                    const assert = (condition, message) => { if (!condition) throw Error(message); };
                    const wait = async (condition, message) => {
                        const deadline = Date.now() + 5000;
                        while (!(await condition())) {
                            if (Date.now() >= deadline) throw Error(message);
                            await new Promise(resolve => setTimeout(resolve, 25));
                        }
                    };
                    const select = get('btn-fs-select-current');
                    const chips = get('rig-skeleton-chips');
                    const connect = get('btn-rig-add-skel');
                    const firstEndpoint = get('rig-skel-a');
                    const secondEndpoint = get('rig-skel-b');
                    const hint = get('rig-skeleton-hint');
                    const choosePair = (a, b) => {
                        firstEndpoint.value = a;
                        firstEndpoint.dispatchEvent(new Event('change', {bubbles: true}));
                        secondEndpoint.value = b;
                        secondEndpoint.dispatchEvent(new Event('change', {bubbles: true}));
                    };
                    const chooseSubfolder = async (field, parent, child) => {
                        get(field).value = parent;
                        document.querySelector('[data-browse-target="' + field + '"]').click();
                        await wait(() => !select.disabled, 'Parent folder did not load');
                        const row = [...get('fs-entries-list').children].find(
                            entry => entry.firstElementChild.textContent === child);
                        assert(row, 'Folder missing from the picker: ' + child);
                        row.click();
                        assert(select.disabled, 'Picker still offered the parent while opening the child');
                        await wait(() => !select.disabled, 'Child folder did not load');
                        select.click();
                        const chosen = get(field).value;
                        assert(chosen.split(/[\\\\/]/).at(-1) === child, 'Picker selected the wrong folder');
                        return chosen;
                    };

                    assert(connect.disabled, 'A rig without keypoints offered a connection');
                    get('rig-new-camera').value = 'SideCam';
                    get('btn-rig-add-camera').click();
                    assert(get('crop-source-cam-select').value === 'SideCam',
                        'Unsaved camera was not synced into the sample frame selector');

                    // Sample frame view loads via custom video picker BEFORE saving config.yml
                    const vcToggle = get('toggle-virtual-cameras');
                    vcToggle.checked = true;
                    vcToggle.dispatchEvent(new Event('change', {bubbles: true}));
                    assert(!get('crop-drawer-wrapper').classList.contains('hidden'),
                        'Crop drawer did not appear before saving config');
                    assert(get('crop-custom-video-details').open,
                        'Custom video disclosure was not open before trials were imported');
                    get('crop-video-path').value = root + '/new run/raw files';
                    get('btn-crop-browse-video').click();
                    await wait(() => !select.disabled, 'Custom video folder did not load');
                    const vidRow = [...get('fs-entries-list').children].find(
                        entry => entry.firstElementChild.textContent === 'SideCam.mp4');
                    assert(vidRow, 'Video file missing from custom video browser');
                    vidRow.click();
                    assert(select.textContent === 'Select File', 'Picker did not switch to Select File');
                    select.click();
                    await wait(() => get('crop-canvas-caption').textContent.includes('320 x 160 px'),
                        'Sample frame preview did not render before saving workspace');
                    assert(!app.state.activeConfigPath, 'Previewing a frame unexpectedly created a workspace');
                    vcToggle.checked = false;
                    vcToggle.dispatchEvent(new Event('change', {bubbles: true}));
                    for (const landmark of ['tail', 'nose', 'paw']) {
                        get('rig-new-bodypart').value = landmark;
                        get('btn-rig-add-bodypart').click();
                    }
                    assert(firstEndpoint.value !== secondEndpoint.value, 'Both endpoints defaulted to the same landmark');
                    choosePair('nose', 'paw');
                    assert(hint.textContent === 'Connect nose to paw.' && !connect.disabled, 'The selected pair was not shown');
                    connect.click();
                    assert(chips.children.length === 1 && chips.textContent.includes('nose — paw'),
                        'The selected connection did not appear');
                    assert(firstEndpoint.value === 'nose' && secondEndpoint.value === 'paw',
                        'Adding a connection changed the selection');
                    assert(hint.textContent === 'nose and paw are connected.' && connect.disabled,
                        'The connected pair was still offered');
                    choosePair('paw', 'nose');
                    assert(connect.disabled, 'The reversed connection was still offered');
                    choosePair('tail', 'tail');
                    assert(connect.disabled, 'A self-connection was offered');
                    choosePair('nose', 'paw');
                    const work = await chooseSubfolder('cfg-analysis-root', root, 'new run');
                    get('btn-save-full-config').click();
                    await wait(() => Boolean(app.state.activeConfigPath), 'Workspace was not created');
                    const first = (await app.apiGet('/api/config')).config;
                    assert(first.skeleton.some(pair => pair.join('-') === 'nose-paw'), 'First save dropped the connection');
                    assert(first.paths.analysis_root === work, 'First save dropped the working folder');
                    await app.switchView('step-setup');

                    const raw = await chooseSubfolder('cfg-raw-root', work, 'raw files');
                    choosePair('paw', 'tail');
                    connect.click();
                    await app.switchView('step-ingest');
                    await app.switchView('step-setup');
                    assert(get('cfg-raw-root').value === raw, 'Switching views reset the selected folder');
                    assert(chips.children.length === 2, 'Switching views reset the connections');
                    assert(firstEndpoint.value === 'paw' && secondEndpoint.value === 'tail',
                        'Switching views reset the selected endpoints');
                    get('btn-save-full-config').click();
                    await wait(async () => {
                        const config = (await app.apiGet('/api/config')).config;
                        return config.paths.raw_root === raw
                            && config.skeleton.length === 2
                            && config.skeleton.some(pair => pair.join('-') === 'paw-tail');
                    }, 'Rig edits were not saved');
                    await app.switchView('step-ingest');
                    assert(get('ingest-source-dir').value === raw, 'Ingest kept the previous default source');
                })(__ROOT__)
            """.replace("__ROOT__", json.dumps(str(tmp_path))))

    try:
        deadline = time.monotonic() + 10
        while True:
            try:
                with urlopen(f"{base_url}/api/health", timeout=1):
                    break
            except OSError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.05)
        asyncio.run(verify())
    finally:
        server.should_exit = True
        thread.join(timeout=10)


def test_comma_lists_separate_model_dir_and_smart_sync_1based_picker_in_browser(tmp_path):
    browser_bin = discover_browser_executable()
    if not browser_bin:
        pytest.skip("Chromium, Chrome or Edge is required for this browser test.")

    import cv2
    import numpy as np

    workspace = tmp_path / "workspace"
    shared_models = tmp_path / "shared_models"
    shared_models.mkdir(parents=True)
    raw_root = tmp_path / "raw_session"
    trial = raw_root / "2026-05-08" / "exp_1" / "09-35-24"
    trial.mkdir(parents=True)

    for cam in ("FaceCam", "FrontCam", "SideCam"):
        writer = cv2.VideoWriter(str(trial / f"{cam}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 64))
        assert writer.isOpened()
        for idx in range(4):
            writer.write(np.full((64, 64, 3), 40 + idx * 20, dtype=np.uint8))
        writer.release()
        (trial / f"{cam}-relative times.txt").write_text(
            "1\t0.000\t08-05-2026;09:35:26.3120\n"
            "2\t4.346\t08-05-2026;09:35:26.3160\n"
            "3\t8.692\t08-05-2026;09:35:26.3200\n"
            "4\t13.042\t08-05-2026;09:35:26.3250\n",
            encoding="utf-8",
        )
        (trial / f"{cam}_timestamps.csv").write_text(
            "Frame,Timestamp\n"
            "0,2026-05-08T09:35:26.3120Z\n"
            "1,2026-05-08T09:35:26.3160Z\n"
            "2,2026-05-08T09:35:26.3200Z\n"
            "3,2026-05-08T09:35:26.3250Z\n",
            encoding="utf-8",
        )
    (trial / "encoder_log.txt").write_text("09:35:26:082 78602786502 46.2989 -0.0382\n", encoding="utf-8")

    os_env_profiles = tmp_path / "profiles.json"
    import os

    prev_prof = os.environ.get("BEHAVIOR_COMPUTE_PROFILES")
    os.environ["BEHAVIOR_COMPUTE_PROFILES"] = str(os_env_profiles)

    app = create_app(db_path=tmp_path / "browser2.db")
    port = _find_free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"

    async def verify():
        async with CdpBrowserSession(browser_bin, 1360, 900, 1) as browser:
            await browser.goto(base_url)
            await browser.evaluate(
                """
                (async (input) => {
                    const app = await import('/static/app.js');
                    const get = (id) => document.getElementById(id);
                    const assert = (cond, msg) => { if (!cond) throw Error(msg); };
                    const wait = async (cond, msg) => {
                        const deadline = Date.now() + 8000;
                        while (!(await cond())) {
                            if (Date.now() >= deadline) throw Error(msg);
                            await new Promise((r) => setTimeout(r, 25));
                        }
                    };

                    await app.switchView('step-setup');
                    assert(getComputedStyle(get('global-toast')).position === 'fixed',
                        'Global toast notification must be fixed to the viewport');
                    assert(get('rig-save-status').textContent.includes('Not saved'),
                        'Initial rig save pill did not show Not saved yet: ' + get('rig-save-status').textContent);

                    // 1. Comma/semicolon multi-camera entry + trailing-comma live chip + auto-commit un-added keypoints on Save
                    get('rig-new-camera').value = 'FaceCam, FrontCam; SideCam, FaceCam';
                    get('btn-rig-add-camera').click();
                    assert(get('rig-cameras-chips').children.length === 3, 'Comma/semicolon cameras did not split/deduplicate');
                    assert(get('rig-save-status').textContent.includes('Unsaved'),
                        'Adding cameras did not flip rig-save-status to Unsaved changes');

                    const bpInput = get('rig-new-bodypart');
                    bpInput.value = 'head_bar,';
                    bpInput.dispatchEvent(new Event('input', {bubbles: true}));
                    assert(get('rig-bodyparts-chips').children.length === 1 && bpInput.value === '',
                        'Trailing comma did not commit head_bar chip immediately');

                    // Leave 'left_paw, right_paw' un-added in input and verify Save Rig Configuration auto-commits them
                    bpInput.value = 'left_paw, right_paw';
                    get('cfg-analysis-root').value = input.workspace;
                    get('cfg-model-dir').value = input.shared_models;
                    get('cfg-model-dir').dispatchEvent(new Event('input', {bubbles: true}));
                    assert(get('rig-resolved-layout').textContent.includes(input.shared_models),
                        'Resolved Folder Layout did not reflect separate Trained Models Folder');

                    get('btn-save-full-config').click();
                    await wait(() => Boolean(app.state.activeConfigPath), 'Workspace did not save');
                    await wait(() => get('rig-save-status').textContent.trim() === 'Saved',
                        'Rig save badge did not confirm Saved: ' + get('rig-save-status').textContent);
                    assert(get('rig-save-caption').textContent.includes('Saved to config.yml at'),
                        'Rig save caption did not show saved timestamp: ' + get('rig-save-caption').textContent);
                    assert(!get('global-toast').classList.contains('hidden') && get('global-toast').textContent.includes('Rig configuration saved'),
                        'Global toast did not confirm Rig configuration saved');
                    const snap1 = await app.apiGet('/api/config');
                    assert(JSON.stringify(snap1.config.cameras) === JSON.stringify(['FaceCam', 'FrontCam', 'SideCam']),
                        'Saved cameras mismatch: ' + JSON.stringify(snap1.config.cameras));
                    assert(JSON.stringify(snap1.config.bodyparts) === JSON.stringify(['head_bar', 'left_paw', 'right_paw']),
                        'Un-added comma keypoints were lost on Save: ' + JSON.stringify(snap1.config.bodyparts));
                    assert(snap1.config.paths.model_dir === input.shared_models,
                        'Separate paths.model_dir was not persisted');

                    // 2. Verify Train & Track surface the separated Trained Models Folder + Train dirty rebuild indicator
                    await app.switchView('step-train');
                    await wait(() => get('train-storage-strip').textContent.includes('shared_models'),
                        'Train step did not display separated Trained Models Folder');
                    get('cfg-lp-h').value = '384';
                    get('cfg-lp-h').dispatchEvent(new Event('input', {bubbles: true}));
                    assert(get('train-config-status').textContent.includes('Rebuild LP dataset needed'),
                        'Changing image size did not indicate Rebuild LP dataset needed');
                    await app.switchView('step-track');
                    await wait(() => get('track-storage-strip').textContent.includes('shared_models'),
                        'Track step did not display separated Trained Models Folder');

                    // 2b. Step 6 (Calibrate) board save status feedback
                    await app.switchView('step-calibrate');
                    get('calib-square-mm').value = '25.0';
                    get('calib-square-mm').dispatchEvent(new Event('input', {bubbles: true}));
                    assert(get('calib-board-save-status').textContent.includes('Unsaved'),
                        'Editing square size did not mark calib-board-save-status dirty');
                    get('btn-write-calib-toml').click();
                    await wait(() => get('calib-board-save-status').textContent.includes('Board saved'),
                        'Saving calibration board config did not confirm Board saved');
                    assert(get('calib-path-caption').textContent.includes('saved at'),
                        'Calibration path caption did not show saved timestamp');

                    // 3. Comma-separated Environment Modules & inline save feedback in Compute Server Profiles
                    await app.openComputeProfilesModal();
                    get('btn-hpc-new-profile').click();
                    assert(get('prof-save-status').textContent.includes('Unsaved'),
                        'New server profile did not display Unsaved status badge');
                    get('prof-id').value = 'comma-hpc';
                    get('prof-name').value = 'Comma HPC';
                    get('prof-kind').value = 'hpc';
                    get('prof-kind').dispatchEvent(new Event('change', {bubbles: true}));
                    get('prof-host').value = 'hpc.example.org';
                    get('prof-modules').value = 'cuda/12.1, gcc/11.4; cudnn/8.9\\ncuda/12.1';
                    get('btn-prof-save').click();
                    await wait(async () => {
                        const profs = (await app.apiGet('/api/compute/profiles')).profiles;
                        const found = profs.find((p) => p.id === 'comma-hpc');
                        return found && JSON.stringify(found.module_loads) === JSON.stringify(['cuda/12.1', 'gcc/11.4', 'cudnn/8.9']);
                    }, 'Comma-separated HPC modules were not split and deduplicated');
                    await wait(() => get('prof-save-status').textContent.includes('Profile saved'),
                        'Compute profile save badge did not confirm Profile saved');
                    document.querySelector('[data-close-modal="modal-compute-profiles"]').click();

                    // 4. Step 2 (Ingest): AOL default preset, candidate picker, auto-detection & 1-based -> 0-based column save
                    await app.switchView('step-ingest');
                    assert(get('cfg-sync-mode').value === 'aol_tsv',
                        'New workspace did not default to aol_tsv: ' + get('cfg-sync-mode').value);

                    const rawInp = get('ingest-source-dir');
                    rawInp.value = input.raw_root;
                    rawInp.dispatchEvent(new Event('input', {bubbles: true}));
                    get('btn-preview-raw-trials').click();
                    await wait(() => get('raw-preview-summary').textContent.includes('1 candidate trial folder'),
                        'Trial scan summary did not render');
                    await wait(() => get('sync-detection-panel').querySelectorAll('.sync-candidate-btn').length === 3,
                        'Expected 3 discovered timing candidates (AOL txt, Bonsai csv, encoder_log.txt)');

                    const panelText = get('sync-detection-panel').textContent;
                    assert(panelText.includes('{camera}-relative times.txt') && panelText.includes('encoder_log.txt'),
                        'Candidate picker did not list both camera sidecars and non-camera files');
                    assert(panelText.includes('DD-MM-YYYY;HH:MM:SS.ffff') && panelText.includes('Column 3'),
                        'AOL wall-clock format and 1-based Column 3 were not displayed');

                    // Click the Bonsai CSV candidate button and verify live auto-switch to 1-based Column 2 & Comma
                    const csvBtn = [...get('sync-detection-panel').querySelectorAll('.sync-candidate-btn')]
                        .find((b) => b.dataset.candPattern === '{camera}_timestamps.csv');
                    assert(csvBtn, 'Bonsai CSV candidate button missing');
                    csvBtn.click();
                    await wait(() => get('cfg-sync-mode').value === 'bonsai_csv'
                        && get('cfg-sync-tscol-picker').value === '2',
                        'Clicking CSV candidate did not switch to bonsai_csv and 1-based Column 2');
                    assert(get('cfg-sync-framecol-picker').value === '1',
                        'Frame column picker did not select 1-based Column 1');
                    assert(get('cfg-sync-delimiter-select').value === ',',
                        'Delimiter selector did not auto-select Comma (,)');

                    // Manually switch Frame Number Column to None and save via a mocked /api/ingest launch
                    get('cfg-sync-framecol-picker').value = 'none';
                    get('cfg-sync-framecol-picker').dispatchEvent(new Event('change', {bubbles: true}));
                    const fetchActual = window.fetch;
                    window.fetch = (url, opts) => {
                        const p = new URL(url, location.origin).pathname;
                        if (opts?.method === 'POST' && p === '/api/ingest') {
                            return Promise.resolve(new Response(JSON.stringify({
                                job: {id: 'cap', status: 'completed', config_path: app.state.activeConfigPath}
                            }), {status: 200, headers: {'Content-Type': 'application/json'}}));
                        }
                        if (p === '/api/jobs/cap/logs') {
                            return Promise.resolve(new Response(JSON.stringify({logs: []}),
                                {status: 200, headers: {'Content-Type': 'application/json'}}));
                        }
                        return fetchActual(url, opts);
                    };
                    get('btn-launch-ingest').click();
                    await wait(async () => {
                        const s = (await app.apiGet('/api/config')).config.sync;
                        return s && s.pattern === '{camera}_timestamps.csv'
                            && s.delimiter === ','
                            && s.frame_col === null
                            && s.timestamp_col === 1;
                    }, '1-based Column 2 / Frame None did not save as 0-based timestamp_col=1, frame_col=null');
                })(__INPUT__)
                """.replace(
                    "__INPUT__",
                    json.dumps(
                        {
                            "workspace": str(workspace),
                            "shared_models": str(shared_models),
                            "raw_root": str(raw_root),
                        }
                    ),
                )
            )

    try:
        deadline = time.monotonic() + 10
        while True:
            try:
                with urlopen(f"{base_url}/api/health", timeout=1):
                    break
            except OSError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.05)
        asyncio.run(verify())
    finally:
        if prev_prof is None:
            os.environ.pop("BEHAVIOR_COMPUTE_PROFILES", None)
        else:
            os.environ["BEHAVIOR_COMPUTE_PROFILES"] = prev_prof
        server.should_exit = True
        thread.join(timeout=10)
