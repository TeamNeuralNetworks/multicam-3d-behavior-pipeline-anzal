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
