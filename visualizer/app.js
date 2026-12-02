import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { PLYLoader } from 'three/addons/loaders/PLYLoader.js';
import * as GaussianSplats3D from '@mkkellogg/gaussian-splats-3d';

// Application State
let scenesManifest = null;   // scenes.json: per-scene data paths, models, comparison methods
let sceneCfg = null;         // active entry of scenesManifest.scenes
let sceneLoadToken = 0;      // guards against out-of-order async loads when switching scenes
let gridHelper = null;
let sceneData = null;
let methodSeamsData = null;      // method_seams.json: rendered-depth 1D seam detections per method
let oracleSeamData = null;       // oracle_seam.json: 3D Weld-Plane Oracle curve + per-frame 2D lines
let currentFrameIdx = 0;
let currentChannel = 'rgb';      // 'rgb' | 'depth'
let currentDepthStat = 'median'; // 'mean' | 'median' (falls back to mean if method has no median/ray-plane)
let showSeamOverlay = true;      // toggle paper 1D seam centerline + width overlay on GT & Render
let showOracleSeam = true;       // toggle 3D Weld-Plane Oracle seam line on GT & Render
let isPlaying = false;
let playInterval = null;

// Three.js Globals
let scene, camera, renderer, controls;
let trajectoryLine, frustumGroup, currentCamMarker, plateMesh;
let dropInViewer = null;
let lidarPointsObj = null;
let pgsrMeshObj = null;
let pgsrMeshMaterials = null;
let oracleCurveObj = null;
let frustumMeshes = [];
let raycaster, mouse;

// WASD fly state (camera-relative; Q/E = down/up, Shift = fast)
const FLY_SPEED = 0.3; // m/s
const FLY_FAST_MULTIPLIER = 4;
const FLY_KEYS = ['KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyQ', 'KeyE'];
const flyKeys = new Set();
let flyFast = false;
let lastFrameTime = 0;

// Animation state
let isAnimatingCamera = false;
let animStartPos = new THREE.Vector3();
let animEndPos = new THREE.Vector3();
let animStartQuat = new THREE.Quaternion();
let animEndQuat = new THREE.Quaternion();
let animStartTime = 0;
let animDuration = 500; // ms

// Helper: Construct Three.js Matrix4 from 4x4 row-major array
function getC2WMatrix(c2wArray) {
    const m = new THREE.Matrix4();
    m.set(
        c2wArray[0][0], c2wArray[0][1], c2wArray[0][2], c2wArray[0][3],
        c2wArray[1][0], c2wArray[1][1], c2wArray[1][2], c2wArray[1][3],
        c2wArray[2][0], c2wArray[2][1], c2wArray[2][2], c2wArray[2][3],
        c2wArray[3][0], c2wArray[3][1], c2wArray[3][2], c2wArray[3][3]
    );
    return m;
}

// Helper: Convert OpenCV C2W (+X right, +Y down, +Z look) to Three.js Camera Pose (+X right, +Y up, -Z look)
function getThreeCameraPose(c2wArray) {
    const c2w = getC2WMatrix(c2wArray);
    const cv2three = new THREE.Matrix4().makeScale(1, -1, -1);
    const threeCamMat = c2w.clone().multiply(cv2three);
    const pos = new THREE.Vector3().setFromMatrixPosition(c2w);
    const quat = new THREE.Quaternion().setFromRotationMatrix(threeCamMat);
    const lookDir = new THREE.Vector3(c2wArray[0][2], c2wArray[1][2], c2wArray[2][2]).normalize();
    return { pos, quat, lookDir };
}

// Initialize App
async function init() {
    initThreeJS();
    initCurtainSlider();
    initUIEventListeners();

    try {
        scenesManifest = await (await fetch(`scenes.json?v=${Date.now()}`)).json();
        const select = document.getElementById('scene-select');
        select.innerHTML = '';
        Object.entries(scenesManifest.scenes).forEach(([id, cfg]) => {
            const opt = document.createElement('option');
            opt.value = id;
            opt.textContent = cfg.label;
            select.appendChild(opt);
        });
        const requested = new URLSearchParams(window.location.search).get('scene');
        const sceneId = scenesManifest.scenes[requested] ? requested : scenesManifest.default;
        select.value = sceneId;
        await loadScene(sceneId);
    } catch (e) {
        console.error('Failed to load scenes.json / scene data:', e);
    }
}

// Load (or switch to) a scene described in scenes.json
async function loadScene(sceneId) {
    const token = ++sceneLoadToken;
    sceneCfg = scenesManifest.scenes[sceneId];

    const data = await (await fetch(`${sceneCfg.scene_data}?v=${Date.now()}`)).json();
    if (token !== sceneLoadToken) return;
    sceneData = data;

    // Load precomputed rendered-depth 1D seam detections for real-time canvas overlay
    methodSeamsData = null;
    if (sceneCfg.method_seams_json) {
        try {
            const resp = await fetch(`${sceneCfg.method_seams_json}?v=${Date.now()}`);
            if (resp.ok && token === sceneLoadToken) methodSeamsData = await resp.json();
        } catch (err) {
            console.warn('Could not load method_seams.json:', err);
        }
    }

    // Load 3D Circumferential Weld-Plane Oracle seam (2D frame projections + 3D world curve)
    oracleSeamData = null;
    if (sceneCfg.oracle_seam_json) {
        try {
            const resp = await fetch(`${sceneCfg.oracle_seam_json}?v=${Date.now()}`);
            if (resp.ok && token === sceneLoadToken) oracleSeamData = await resp.json();
        } catch (err) {
            console.warn('Could not load oracle_seam.json:', err);
        }
    }
    if (token !== sceneLoadToken) return;

    // Tear down the previous scene's objects
    if (trajectoryLine) scene.remove(trajectoryLine);
    if (frustumGroup) scene.remove(frustumGroup);
    if (currentCamMarker) scene.remove(currentCamMarker);
    if (oracleCurveObj) {
        scene.remove(oracleCurveObj);
        oracleCurveObj.traverse((child) => {
            child.geometry?.dispose();
            child.material?.dispose();
        });
        oracleCurveObj = null;
    }
    if (lidarPointsObj) {
        scene.remove(lidarPointsObj);
        lidarPointsObj.geometry?.dispose();
        lidarPointsObj.material?.dispose();
        lidarPointsObj = null;
    }
    if (pgsrMeshObj) {
        scene.remove(pgsrMeshObj);
        pgsrMeshObj.geometry?.dispose();
        if (pgsrMeshMaterials) Object.values(pgsrMeshMaterials).forEach(m => m.dispose());
        pgsrMeshObj = null;
        pgsrMeshMaterials = null;
    }
    trajectoryLine = frustumGroup = currentCamMarker = null;
    frustumMeshes = [];
    isAnimatingCamera = false;

    // Camera vertical FOV from the calibrated intrinsics
    if (sceneData.intrinsics) {
        const h = sceneData.intrinsics.h || 480;
        const fy = sceneData.intrinsics.fy || 386.51;
        camera.fov = 2 * Math.atan((h / 2) / fy) * (180 / Math.PI);
        camera.updateProjectionMatrix();
    }

    // Ground grid only where the scene defines one (longdefect1 world frame)
    if (gridHelper) {
        gridHelper.visible = !!sceneCfg.grid;
        if (sceneCfg.grid) gridHelper.position.fromArray(sceneCfg.grid.position);
    }

    // Model + comparison-method selectors
    const modelSel = document.getElementById('splat-model-select');
    modelSel.innerHTML = '';
    sceneCfg.models.forEach((m, i) => {
        const opt = document.createElement('option');
        opt.value = m.file;
        opt.textContent = m.label;
        if (i === 0) opt.selected = true;
        modelSel.appendChild(opt);
    });
    const methodSel = document.getElementById('compare-method-select');
    methodSel.innerHTML = '';
    sceneCfg.methods.forEach(m => {
        const opt = document.createElement('option');
        opt.value = m.id;
        opt.textContent = m.label;
        if (m.default) opt.selected = true;
        methodSel.appendChild(opt);
    });

    const gtLabel = document.getElementById('curtain-gt-label');
    if (gtLabel) gtLabel.textContent = `◀ ${sceneCfg.gt_label || 'Ground Truth'}`;

    // Depth channel availability for this scene
    const depthBtn = document.querySelector('.channel-btn[data-channel="depth"]');
    const hasDepth = !!(sceneCfg.gt_depth_dir && sceneCfg.methods.some(m => m.depth_dir));
    if (depthBtn) {
        depthBtn.disabled = !hasDepth;
        depthBtn.title = hasDepth ? 'Compare metric depth maps' : 'Depth maps not exported for this scene';
    }
    if (!hasDepth && currentChannel === 'depth') {
        setChannelMode('rgb', false);
    }
    if (sceneCfg.depth_range_mm && sceneCfg.depth_range_mm.length === 2) {
        const [dmin, dmax] = sceneCfg.depth_range_mm;
        const cbMin = document.getElementById('cb-min');
        const cbMid = document.getElementById('cb-mid');
        const cbMax = document.getElementById('cb-max');
        if (cbMin) cbMin.textContent = `${dmin} mm`;
        if (cbMid) cbMid.textContent = `${Math.round((dmin + dmax) / 2)} mm`;
        if (cbMax) cbMax.textContent = `${dmax} mm`;
    }

    // LiDAR & PGSR Mesh layer availability
    const lidarRow = document.getElementById('lidar-toggle-row');
    const lidarSub = document.getElementById('lidar-sub-controls');
    const lidarToggle = document.getElementById('toggle-lidar');
    const hasLidar = !!sceneCfg.lidar_ply;
    if (lidarRow) lidarRow.style.display = hasLidar ? 'flex' : 'none';
    if (lidarSub) lidarSub.style.display = (hasLidar && (!lidarToggle || lidarToggle.checked)) ? 'flex' : 'none';

    const meshRow = document.getElementById('mesh-toggle-row');
    const meshSub = document.getElementById('mesh-sub-controls');
    const meshToggle = document.getElementById('toggle-pgsr-mesh');
    const hasMesh = !!sceneCfg.pgsr_mesh_ply;
    if (meshRow) meshRow.style.display = hasMesh ? 'flex' : 'none';
    if (meshToggle) meshToggle.checked = false;
    if (meshSub) meshSub.style.display = 'none';
    const meshLabel = document.getElementById('mesh-label');
    if (meshLabel) meshLabel.textContent = '🧊 PGSR Surface Mesh (TSDF)';

    const oracle3dRow = document.getElementById('oracle-3d-toggle-row');
    const oracleLegendRow = document.getElementById('oracle-legend-row');
    const oracle3dLabel = document.getElementById('oracle-3d-label');
    const hasOracle3d = !!(oracleSeamData && Array.isArray(oracleSeamData.curve_3d) && oracleSeamData.curve_3d.length >= 2);
    if (oracle3dRow) oracle3dRow.style.display = hasOracle3d ? 'flex' : 'none';
    if (oracleLegendRow) oracleLegendRow.style.display = hasOracle3d ? 'block' : 'none';
    if (oracle3dLabel) {
        const arcLen = oracleSeamData?.meta?.arc_length_m;
        oracle3dLabel.textContent = Number.isFinite(arcLen)
            ? `🎯 3D Oracle Seam (${arcLen.toFixed(2)} m)`
            : '🎯 3D Oracle Seam Line';
    }

    populateCameraSelector();
    build3DScene();
    buildOracle3DCurve();
    resetOverview(false);
    selectFrame(0, false);

    if (hasLidar && (!lidarToggle || lidarToggle.checked)) {
        loadLidarCloud(sceneCfg.lidar_ply, token);
    }
    await loadSplatModel(sceneCfg.models[0].file, token);
}

// Load FAST-LIO2 LiDAR Point Cloud (PLY) into Three.js scene
async function loadLidarCloud(url, token = sceneLoadToken) {
    const label = document.getElementById('lidar-label');
    if (label) label.textContent = '⏳ Loading LiDAR Cloud...';
    try {
        const loader = new PLYLoader();
        const geometry = await loader.loadAsync(`${url}?v=${Date.now()}`);
        if (token !== sceneLoadToken) {
            geometry.dispose();
            return;
        }
        if (lidarPointsObj) {
            scene.remove(lidarPointsObj);
            lidarPointsObj.geometry?.dispose();
            lidarPointsObj.material?.dispose();
        }
        const sizeInput = document.getElementById('lidar-size-slider');
        const ptSize = sizeInput ? parseFloat(sizeInput.value) : 2.5;
        const material = new THREE.PointsMaterial({
            size: ptSize,
            sizeAttenuation: false,
            vertexColors: !!geometry.getAttribute('color'),
            transparent: true,
            opacity: 0.9,
        });
        lidarPointsObj = new THREE.Points(geometry, material);
        const toggle = document.getElementById('toggle-lidar');
        lidarPointsObj.visible = toggle ? toggle.checked : true;
        scene.add(lidarPointsObj);

        const count = geometry.getAttribute('position').count;
        if (label) label.textContent = `📡 FAST-LIO2 LiDAR (${count.toLocaleString()})`;
    } catch (err) {
        console.error('Failed to load LiDAR PLY:', err);
        if (label) label.textContent = '⚠️ LiDAR Cloud Unavailable';
    }
}

// Lazy-load PGSR TSDF Surface Mesh (PLY) into Three.js scene
async function loadPgsrMesh(url, token = sceneLoadToken) {
    const label = document.getElementById('mesh-label');
    if (label) label.textContent = '⏳ Loading PGSR Mesh...';
    try {
        const loader = new PLYLoader();
        const geometry = await loader.loadAsync(`${url}?v=${Date.now()}`);
        if (token !== sceneLoadToken) {
            geometry.dispose();
            return;
        }
        if (!geometry.getAttribute('normal')) {
            geometry.computeVertexNormals();
        }
        const hasColors = !!geometry.getAttribute('color');
        pgsrMeshMaterials = {
            rgb: new THREE.MeshBasicMaterial({ vertexColors: hasColors, side: THREE.DoubleSide }),
            normal: new THREE.MeshNormalMaterial({ side: THREE.DoubleSide }),
            clay: new THREE.MeshStandardMaterial({
                color: 0x94a3b8, roughness: 0.35, metalness: 0.55, side: THREE.DoubleSide
            }),
            wireframe: new THREE.MeshBasicMaterial({
                color: 0x38bdf8, wireframe: true, transparent: true, opacity: 0.65
            }),
        };
        const styleSel = document.getElementById('mesh-style-select');
        const style = styleSel ? styleSel.value : 'rgb';
        pgsrMeshObj = new THREE.Mesh(geometry, pgsrMeshMaterials[style] || pgsrMeshMaterials.rgb);
        const toggle = document.getElementById('toggle-pgsr-mesh');
        pgsrMeshObj.visible = toggle ? toggle.checked : true;
        scene.add(pgsrMeshObj);

        const tris = geometry.index ? geometry.index.count / 3 : geometry.getAttribute('position').count / 3;
        if (label) label.textContent = `🧊 PGSR Mesh (${Math.round(tris / 1000)}k tris)`;
    } catch (err) {
        console.error('Failed to load PGSR mesh PLY:', err);
        if (label) label.textContent = '⚠️ PGSR Mesh Unavailable';
    }
}

// Overview camera: from scenes.json, else from scene_data.json, else fit to the trajectory
function getOverview() {
    if (sceneCfg && sceneCfg.overview) return sceneCfg.overview;
    if (sceneData && sceneData.overview) return sceneData.overview;
    return { position: [0.6, -0.6, -0.8], target: [0.6, 0.0, 0.2], up: [0, -1, 0] };
}

function syncOrbitControlsUp(targetVec) {
    const prevTarget = targetVec ? targetVec.clone() : (controls ? controls.target.clone() : new THREE.Vector3(0.6, 0.0, 0.2));
    if (controls) controls.dispose();
    controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.screenSpacePanning = true;
    controls.minDistance = 0.01;
    controls.maxDistance = 25;
    controls.target.copy(prevTarget);
    controls.update();
}

function resetOverview(animate = true) {
    const ov = getOverview();
    const pos = new THREE.Vector3().fromArray(ov.position);
    const target = new THREE.Vector3().fromArray(ov.target);
    camera.up.fromArray(ov.up);
    syncOrbitControlsUp(target);
    const lookMat = new THREE.Matrix4().lookAt(pos, target, camera.up);
    const quat = new THREE.Quaternion().setFromRotationMatrix(lookMat);
    if (animate) {
        animStartPos.copy(camera.position);
        animStartQuat.copy(camera.quaternion);
        animEndPos.copy(pos);
        animEndQuat.copy(quat);
        animStartTime = performance.now();
        isAnimatingCamera = true;
    } else {
        camera.position.copy(pos);
        camera.quaternion.copy(quat);
        controls.update();
    }
    if (currentCamMarker) currentCamMarker.visible = true;
    frustumMeshes.forEach(m => { m.visible = true; });
}

// 1. Setup Three.js 3D Viewport
function initThreeJS() {
    const container = document.getElementById('threejs-canvas-wrapper');
    const width = container.clientWidth;
    const height = container.clientHeight;

    scene = new THREE.Scene();
    scene.background = new THREE.Color(0x060913);

    // Initial overview perspective
    camera = new THREE.PerspectiveCamera(55, width / height, 0.01, 50);
    camera.up.set(0, -1, 0); // World Up is -Y (orthogonal to +Z look direction)
    camera.position.set(0.6, -0.6, -0.8);

    renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.appendChild(renderer.domElement);

    controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.05;
    controls.target.set(0.6, 0.0, 0.2);

    // Lights
    const ambientLight = new THREE.AmbientLight(0xffffff, 1.2);
    scene.add(ambientLight);

    const dirLight = new THREE.DirectionalLight(0x38bdf8, 1.0);
    dirLight.position.set(2, -2, -2);
    scene.add(dirLight);

    // Coordinate Grid Helper (horizontal ground grid below the robot, low opacity)
    gridHelper = new THREE.GridHelper(4, 20, 0x0ea5e9, 0x1e293b);
    gridHelper.position.set(0.6, 0.25, 0.10);
    gridHelper.material.transparent = true;
    gridHelper.material.opacity = 0.2;
    scene.add(gridHelper);

    // Raycaster for clicking camera frustums in 3D
    raycaster = new THREE.Raycaster();
    mouse = new THREE.Vector2();

    renderer.domElement.addEventListener('pointerdown', () => {
        isAnimatingCamera = false; // let OrbitControls immediately take over on drag
    }, false);
    renderer.domElement.addEventListener('dblclick', onDocumentDoubleClick, false);
    window.addEventListener('resize', onWindowResize, false);

    requestAnimationFrame(renderLoop);
}

function onWindowResize() {
    const container = document.getElementById('threejs-canvas-wrapper');
    if (!container) return;
    camera.aspect = container.clientWidth / container.clientHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(container.clientWidth, container.clientHeight);
}

// 2. Build 3D Trajectory & Camera Frustums
function build3DScene() {
    if (!sceneData || !sceneData.frames) return;

    // A. Trajectory Line
    const trajPoints = [];
    sceneData.frames.forEach(fr => {
        const c2w = getC2WMatrix(fr.c2w);
        const pos = new THREE.Vector3().setFromMatrixPosition(c2w);
        trajPoints.push(pos);
    });

    const trajGeo = new THREE.BufferGeometry().setFromPoints(trajPoints);
    const trajMat = new THREE.LineBasicMaterial({ color: 0x06b6d4, linewidth: 2 });
    trajectoryLine = new THREE.Line(trajGeo, trajMat);
    scene.add(trajectoryLine);

    // B. Camera Frustum Pyramids
    frustumGroup = new THREE.Group();
    frustumMeshes = [];

    const fov = 55 * Math.PI / 180;
    const aspect = 640 / 480;
    const scale = (sceneCfg && sceneCfg.frustum_size) || 0.05; // Pyramid size (m)

    // Layer labels reflect the loaded scene
    let pathLen = 0;
    for (let i = 1; i < trajPoints.length; i++) pathLen += trajPoints[i].distanceTo(trajPoints[i - 1]);
    const fl = document.getElementById('frustums-label');
    if (fl) fl.textContent = `Camera Frustums (${sceneData.frames.length})`;
    const tl = document.getElementById('trajectory-label');
    if (tl) tl.textContent = `Trajectory Path (${pathLen.toFixed(2)} m)`;

    sceneData.frames.forEach((fr, i) => {
        // Wireframe pyramid pointing along +Z (OpenCV camera look direction)
        const wireGeo = createCameraFrustumGeometry(fov, aspect, scale);
        const wireColor = fr.is_val ? 0x10b981 : 0x3b82f6;
        const wireMat = new THREE.LineBasicMaterial({ 
            color: wireColor, 
            transparent: true, 
            opacity: fr.is_val ? 0.9 : 0.35 
        });
        const frustum = new THREE.LineSegments(wireGeo, wireMat);

        const c2w = getC2WMatrix(fr.c2w);
        frustum.applyMatrix4(c2w);
        frustum.userData = { frameIndex: i, isVal: fr.is_val };

        frustumGroup.add(frustum);
        frustumMeshes.push(frustum);
    });

    scene.add(frustumGroup);

    // C. Current Active Camera Marker (Bright Amber)
    const markerGeo = createCameraFrustumGeometry(fov, aspect, scale * 1.4);
    const markerMat = new THREE.LineBasicMaterial({ color: 0xf59e0b, linewidth: 3 });
    currentCamMarker = new THREE.LineSegments(markerGeo, markerMat);
    currentCamMarker.matrixAutoUpdate = false;
    scene.add(currentCamMarker);
}

// Build 3D Circumferential Weld-Plane Oracle seam curve in Three.js world space
function buildOracle3DCurve() {
    if (!oracleSeamData || !Array.isArray(oracleSeamData.curve_3d) || oracleSeamData.curve_3d.length < 2) return;
    const pts = [];
    for (const p of oracleSeamData.curve_3d) {
        if (Array.isArray(p) && p.length === 3 && Number.isFinite(p[0]) && Number.isFinite(p[1]) && Number.isFinite(p[2])) {
            pts.push(new THREE.Vector3(p[0], p[1], p[2]));
        }
    }
    if (pts.length < 2) return;

    const group = new THREE.Group();
    const curve = new THREE.CatmullRomCurve3(pts);
    // 1.2 mm radius glowing spring-green physical weld centerline tube + crisp core line
    const tubeGeo = new THREE.TubeGeometry(curve, Math.min(pts.length * 2, 640), 0.0012, 8, false);
    const tubeMat = new THREE.MeshBasicMaterial({
        color: 0x00ff78,
        transparent: true,
        opacity: 0.92,
    });
    group.add(new THREE.Mesh(tubeGeo, tubeMat));

    const lineGeo = new THREE.BufferGeometry().setFromPoints(pts);
    const lineMat = new THREE.LineBasicMaterial({ color: 0xa7f3d0 });
    group.add(new THREE.Line(lineGeo, lineMat));

    const toggle = document.getElementById('toggle-oracle-3d');
    group.visible = toggle ? toggle.checked : true;
    oracleCurveObj = group;
    scene.add(oracleCurveObj);
}

function createCameraFrustumGeometry(fov, aspect, depth) {
    const halfH = Math.tan(fov / 2) * depth;
    const halfW = halfH * aspect;

    const vertices = new Float32Array([
        0, 0, 0,   -halfW, -halfH, depth,
        0, 0, 0,    halfW, -halfH, depth,
        0, 0, 0,    halfW,  halfH, depth,
        0, 0, 0,   -halfW,  halfH, depth,
        -halfW, -halfH, depth,   halfW, -halfH, depth,
         halfW, -halfH, depth,   halfW,  halfH, depth,
         halfW,  halfH, depth,  -halfW,  halfH, depth,
        -halfW,  halfH, depth,  -halfW, -halfH, depth
    ]);

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(vertices, 3));
    return geo;
}

// 2.5 Load and Render 3D Gaussian Splats via DropInViewer
async function loadSplatModel(filename = 'model.splat', token = sceneLoadToken) {
    const label = document.getElementById('splats-label');
    if (label) label.textContent = '⏳ Loading 3D Gaussian Splats...';

    try {
        if (token !== sceneLoadToken) return; // scene switched meanwhile
        if (dropInViewer) {
            scene.remove(dropInViewer);
            if (dropInViewer.viewer) {
                dropInViewer.viewer.dispose();
            }
            dropInViewer = null;
        }

        dropInViewer = new GaussianSplats3D.DropInViewer({
            // GPU sort skips uploading splat centers to the sort worker, which then clamps
            // its render count to 0 uploaded splats -> instanceCount stays 0 and nothing draws.
            gpuAcceleratedSort: false,
            sharedMemoryForWorkers: false
        });
        scene.add(dropInViewer);

        // Cache-bust: python http.server sends no Cache-Control, so regenerated .splat files
        // would otherwise be served stale. Query string hides the extension, so set format explicitly.
        const thisViewer = dropInViewer;
        await thisViewer.addSplatScene(`${filename}?v=${Date.now()}`, {
            format: GaussianSplats3D.SceneFormat.Splat,
            splatAlphaRemovalThreshold: 5,
            showLoadingUI: false
        });
        if (token !== sceneLoadToken || thisViewer !== dropInViewer) return; // superseded

        const toggle = document.getElementById('toggle-splats');
        if (toggle) dropInViewer.visible = toggle.checked;

        const drawn = dropInViewer.viewer.splatMesh.getSplatCount();
        if (label) label.textContent = `✨ 3D Gaussian Splats (${drawn.toLocaleString()})`;
        console.log(`Successfully loaded 3D Gaussian Splatting scene: ${filename} (${drawn} splats)`);
    } catch (err) {
        console.error('Failed to load splat model with DropInViewer:', err);
        if (label) label.textContent = '⚠️ Splats Render Fallback';
    }
}

// 3. Double-Click Raycaster (snap to camera frustum on double-click only)
function onDocumentDoubleClick(event) {
    const rect = renderer.domElement.getBoundingClientRect();
    mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

    raycaster.setFromCamera(mouse, camera);
    const intersects = raycaster.intersectObjects(frustumMeshes, true);

    if (intersects.length > 0) {
        let hit = intersects[0].object;
        while (hit && hit.userData.frameIndex === undefined && hit.parent) {
            hit = hit.parent;
        }
        if (hit && hit.userData.frameIndex !== undefined) {
            selectFrame(hit.userData.frameIndex, true);
        }
    }
}

// 4. Camera Snapping & Smooth Fly-In
function snapCameraToCurrentFrame() {
    if (!sceneData || !sceneData.frames[currentFrameIdx]) return;

    const fr = sceneData.frames[currentFrameIdx];
    const { pos, quat, lookDir } = getThreeCameraPose(fr.c2w);

    animStartPos.copy(camera.position);
    animStartQuat.copy(camera.quaternion);

    animEndPos.copy(pos);
    animEndQuat.copy(quat);

    // Target point directly ahead along camera optical axis (+Z_cv) into the weld seam
    const snapDist = (sceneCfg && sceneCfg.snap_target_dist) || 0.20;
    const target = pos.clone().addScaledVector(lookDir, snapDist);
    // Align OrbitControls polar axis to this camera's actual screen-up vector
    const camUp = new THREE.Vector3(0, 1, 0).applyQuaternion(quat).normalize();
    camera.up.copy(camUp);
    syncOrbitControlsUp(target);

    // Hide active camera marker and frustum when snapped so it doesn't block the camera lens
    if (currentCamMarker) currentCamMarker.visible = false;
    frustumMeshes.forEach((m, i) => {
        m.visible = (i !== currentFrameIdx);
    });

    animStartTime = performance.now();
    isAnimatingCamera = true;
}

// Translate camera and orbit target together so mouse orbiting still works after flying
// WASD = screen-space pan (W/S up/down, A/D left/right), E/Q = forward/backward
function applyFlyMovement(dt) {
    const move = new THREE.Vector3(
        (flyKeys.has('KeyD') ? 1 : 0) - (flyKeys.has('KeyA') ? 1 : 0),
        (flyKeys.has('KeyW') ? 1 : 0) - (flyKeys.has('KeyS') ? 1 : 0),
        (flyKeys.has('KeyQ') ? 1 : 0) - (flyKeys.has('KeyE') ? 1 : 0) // camera looks down -Z
    );
    if (move.lengthSq() === 0) return;
    const speed = FLY_SPEED * (flyFast ? FLY_FAST_MULTIPLIER : 1);
    move.normalize().multiplyScalar(speed * dt).applyQuaternion(camera.quaternion);
    camera.position.add(move);
    controls.target.add(move);
}

function renderLoop(time) {
    requestAnimationFrame(renderLoop);

    const dt = Math.min((time - lastFrameTime) / 1000, 0.1);
    lastFrameTime = time;

    if (flyKeys.size > 0) {
        isAnimatingCamera = false; // manual flight cancels a snap animation
        applyFlyMovement(dt);
    }

    if (isAnimatingCamera) {
        const elapsed = time - animStartTime;
        const progress = Math.min(elapsed / animDuration, 1.0);
        const ease = 0.5 - 0.5 * Math.cos(progress * Math.PI); // easeInOutSine

        camera.position.lerpVectors(animStartPos, animEndPos, ease);
        camera.quaternion.slerpQuaternions(animStartQuat, animEndQuat, ease);

        if (progress >= 1.0) {
            isAnimatingCamera = false;
            camera.position.copy(animEndPos);
            camera.quaternion.copy(animEndQuat);
            if (sceneData && sceneData.frames[currentFrameIdx]) {
                const fr = sceneData.frames[currentFrameIdx];
                const { pos, lookDir } = getThreeCameraPose(fr.c2w);
                const snapDist = (sceneCfg && sceneCfg.snap_target_dist) || 0.25;
                controls.target.copy(pos.clone().addScaledVector(lookDir, snapDist));
            }
        }
    } else {
        controls.update();
    }

    renderer.render(scene, camera);
}

// 5. Populate Frame Selector Dropdown
function populateCameraSelector() {
    const select = document.getElementById('camera-select');
    select.innerHTML = '';

    // First group: Validation frames
    const valOptGroup = document.createElement('optgroup');
    valOptGroup.label = '── Validation Frames (Held-out Test) ──';

    const trainOptGroup = document.createElement('optgroup');
    trainOptGroup.label = '── Training Frames ──';

    sceneData.frames.forEach((fr, i) => {
        const opt = document.createElement('option');
        opt.value = i;
        if (fr.is_val) {
            opt.textContent = `★ Frame ${fr.file_name} (Val Test #${fr.val_idx})`;
            valOptGroup.appendChild(opt);
        } else {
            opt.textContent = `Frame ${fr.file_name}`;
            trainOptGroup.appendChild(opt);
        }
    });

    select.appendChild(valOptGroup);
    select.appendChild(trainOptGroup);

    // Timeline Slider Range
    const slider = document.getElementById('timeline-slider');
    slider.min = 0;
    slider.max = sceneData.frames.length - 1;
    slider.value = 0;
}

// 6. Select Frame
function selectFrame(idx, snap = false) {
    if (!sceneData || idx < 0 || idx >= sceneData.frames.length) return;
    currentFrameIdx = idx;

    const fr = sceneData.frames[idx];

    // Update Dropdown & Slider
    const camSelect = document.getElementById('camera-select');
    if (camSelect) camSelect.value = idx;
    const timeSlider = document.getElementById('timeline-slider');
    if (timeSlider) timeSlider.value = idx;
    const timeCurrent = document.getElementById('time-current');
    if (timeCurrent) timeCurrent.textContent = `Frame ${idx}: ${fr.file_name}`;

    // Update Telemetry Panel
    const telId = document.getElementById('tel-id');
    if (telId) telId.textContent = `#${idx}${fr.is_val ? ' (Val Test #' + fr.val_idx + ')' : ''}`;
    const telTime = document.getElementById('tel-time');
    const tSec = (sceneCfg && sceneCfg.time_mode === 'timestamp' && fr.timestamp !== undefined) ? fr.timestamp : idx * 0.1;
    if (telTime) telTime.textContent = `${tSec.toFixed(2)} s`;
    const telX = document.getElementById('tel-x');
    if (telX) telX.textContent = `${fr.c2w[0][3] >= 0 ? '+' : ''}${fr.c2w[0][3].toFixed(3)} m`;
    const telY = document.getElementById('tel-y');
    if (telY) telY.textContent = `${fr.c2w[1][3] >= 0 ? '+' : ''}${fr.c2w[1][3].toFixed(3)} m`;
    const telZ = document.getElementById('tel-z');
    if (telZ) telZ.textContent = `${fr.c2w[2][3] >= 0 ? '+' : ''}${fr.c2w[2][3].toFixed(3)} m`;
    const telDist = document.getElementById('tel-dist');
    if (telDist) {
        telDist.textContent = (fr.standoff_mm !== undefined && fr.standoff_mm !== null)
            ? `${fr.standoff_mm.toFixed(1)} mm (D405)`
            : `~${((0.18 - fr.c2w[2][3]) * 100).toFixed(1)} cm`;
    }

    // Update Active Camera Frustum Marker
    if (currentCamMarker) {
        const c2w = getC2WMatrix(fr.c2w);
        currentCamMarker.matrix.copy(c2w);
    }

    // Update Frustum Colors in Viewport
    frustumMeshes.forEach((mesh, i) => {
        if (i === idx) {
            mesh.material.color.setHex(0xf59e0b); // Active Gold
            mesh.material.opacity = 1.0;
        } else {
            mesh.material.color.setHex(mesh.userData.isVal ? 0x10b981 : 0x3b82f6);
            mesh.material.opacity = mesh.userData.isVal ? 0.9 : 0.35;
        }
    });

    // Update Images in Comparison Panel
    updateComparisonImages(fr);

    if (snap) {
        snapCameraToCurrentFrame();
    }
}

// gsplat eval PNGs are a [GT | render] canvas (canvas_list = [pixels, colors]); keep only the render half
let renderRequestId = 0;
function setRenderImage(imgEls, path) {
    const requestId = ++renderRequestId;
    const src = new Image();
    src.onload = () => {
        if (requestId !== renderRequestId) return; // a newer frame was selected meanwhile
        const w = src.naturalWidth / 2;
        const canvas = document.createElement('canvas');
        canvas.width = w;
        canvas.height = src.naturalHeight;
        canvas.getContext('2d').drawImage(src, w, 0, w, src.naturalHeight, 0, 0, w, src.naturalHeight);
        const url = canvas.toDataURL('image/png');
        imgEls.forEach(el => { el.src = url; });
    };
    src.src = path;
}

function renderMetrics(metrics) {
    const row = document.getElementById('metrics-row');
    row.innerHTML = '';
    metrics.forEach(([label, value]) => {
        const pill = document.createElement('div');
        pill.className = 'metric-pill';
        pill.innerHTML = `<span class="mp-label"></span><span class="mp-val"></span>`;
        pill.children[0].textContent = label;
        pill.children[1].textContent = value;
        row.appendChild(pill);
    });
}

function setChannelMode(channel, refresh = true) {
    currentChannel = channel;
    document.querySelectorAll('.channel-btn').forEach(b => {
        b.classList.toggle('active', b.getAttribute('data-channel') === channel);
    });
    if (refresh && sceneData) {
        updateComparisonImages(sceneData.frames[currentFrameIdx]);
    }
}

function setDepthStat(stat, refresh = true) {
    currentDepthStat = stat;
    document.querySelectorAll('.depth-stat-btn').forEach(b => {
        b.classList.toggle('active', b.getAttribute('data-stat') === stat);
    });
    if (refresh && sceneData) {
        updateComparisonImages(sceneData.frames[currentFrameIdx]);
    }
}

function drawOracleSeamOnCtx(ctx, w, h, orcFrame, dashed, compareErrMm, compareTag) {
    if (!orcFrame) return;
    ctx.save();

    if (orcFrame.in_fov && Number.isFinite(orcFrame.u_top) && Number.isFinite(orcFrame.u_bot)) {
        const xTop = orcFrame.u_top;
        const xBot = orcFrame.u_bot;
        const yBot = h - 1;

        ctx.lineCap = 'round';
        if (dashed) {
            // Dashed spring-green/cyan with dark halo so it stays legible even directly atop 1D seam lines
            ctx.setLineDash([10, 6]);
            ctx.strokeStyle = 'rgba(0, 12, 8, 0.72)';
            ctx.lineWidth = 4.2;
            ctx.beginPath();
            ctx.moveTo(xTop, 0);
            ctx.lineTo(xBot, yBot);
            ctx.stroke();

            ctx.strokeStyle = '#00ff78';
            ctx.lineWidth = 2.2;
            ctx.beginPath();
            ctx.moveTo(xTop, 0);
            ctx.lineTo(xBot, yBot);
            ctx.stroke();
        } else {
            // Exact crisp 2 px spring-green/cyan line from render_oracle_video.py
            ctx.setLineDash([]);
            ctx.strokeStyle = 'rgba(0, 16, 10, 0.45)';
            ctx.lineWidth = 3.2;
            ctx.beginPath();
            ctx.moveTo(xTop, 0);
            ctx.lineTo(xBot, yBot);
            ctx.stroke();

            ctx.strokeStyle = '#00ff78';
            ctx.lineWidth = 2.0;
            ctx.beginPath();
            ctx.moveTo(xTop, 0);
            ctx.lineTo(xBot, yBot);
            ctx.stroke();
        }
        ctx.setLineDash([]);

        const sign = orcFrame.err_mm >= 0 ? '+' : '';
        let text = `3D Oracle: ${sign}${orcFrame.err_mm.toFixed(1)} mm`;
        if (dashed) {
            if (Number.isFinite(compareErrMm)) {
                const diff = Math.abs(compareErrMm - orcFrame.err_mm);
                text += `  ·  |Δ ${compareTag}|: ${diff.toFixed(1)} mm`;
            } else if (compareTag) {
                text += `  ·  ${compareTag}: missed`;
            }
        }
        ctx.font = '600 13px JetBrains Mono, monospace';
        const padX = 10;
        const boxW = Math.ceil(ctx.measureText(text).width) + padX * 2;
        const boxH = 26;
        const boxX = 8;
        const boxY = h - boxH - 8;
        ctx.fillStyle = 'rgba(8, 14, 20, 0.78)';
        ctx.fillRect(boxX, boxY, boxW, boxH);
        ctx.strokeStyle = 'rgba(0, 255, 120, 0.45)';
        ctx.lineWidth = 1;
        ctx.strokeRect(boxX + 0.5, boxY + 0.5, boxW - 1, boxH - 1);
        ctx.fillStyle = '#5effae';
        ctx.fillText(text, boxX + padX, boxY + 18);
    } else {
        const text = '3D Oracle: outside camera FOV';
        ctx.font = '600 13px JetBrains Mono, monospace';
        const padX = 10;
        const boxW = Math.ceil(ctx.measureText(text).width) + padX * 2;
        const boxH = 26;
        const boxX = 8;
        const boxY = h - boxH - 8;
        ctx.fillStyle = 'rgba(8, 14, 20, 0.78)';
        ctx.fillRect(boxX, boxY, boxW, boxH);
        ctx.fillStyle = '#fbbf24';
        ctx.fillText(text, boxX + padX, boxY + 18);
    }

    ctx.restore();
}

function drawGtSeamCanvas(canvasId, orcFrame, showOracle, gt1dActive) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    if (!showOracle || !orcFrame) return;
    drawOracleSeamOnCtx(ctx, w, h, orcFrame, gt1dActive, orcFrame.d405_err_mm, 'D405');
}

function drawRenderSeamCanvas(canvasId, det, labelTitle, enabled, orcFrame, showOracle) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    if (enabled) {
        // Subtle yellow camera center reference line (x = 320)
        ctx.save();
        ctx.strokeStyle = 'rgba(255, 230, 0, 0.75)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(w / 2, 0);
        ctx.lineTo(w / 2, h);
        ctx.stroke();

        if (det) {
            const [x1, y1] = det.p1;
            const [x2, y2] = det.p2;
            const dx = x2 - x1;
            const dy = y2 - y1;
            const len = Math.hypot(dx, dy) || 1;
            const px = -dy / len;
            const py = dx / len;
            const hw = (det.w_px || 0) * 0.5;

            // Amber/orange translucent ±half-width band (distinct from GT green band)
            if (hw > 1.5) {
                ctx.fillStyle = 'rgba(255, 145, 0, 0.25)';
                ctx.beginPath();
                ctx.moveTo(x1 - px * hw, y1 - py * hw);
                ctx.lineTo(x2 - px * hw, y2 - py * hw);
                ctx.lineTo(x2 + px * hw, y2 + py * hw);
                ctx.lineTo(x1 + px * hw, y1 + py * hw);
                ctx.closePath();
                ctx.fill();

                ctx.strokeStyle = 'rgba(255, 165, 0, 0.95)';
                ctx.lineWidth = 1.5;
                ctx.beginPath();
                ctx.moveTo(x1 - px * hw, y1 - py * hw);
                ctx.lineTo(x2 - px * hw, y2 - py * hw);
                ctx.moveTo(x1 + px * hw, y1 + py * hw);
                ctx.lineTo(x2 + px * hw, y2 + py * hw);
                ctx.stroke();
            }

            // Cyan RANSAC inlier dots
            if (det.pts && det.pts.length) {
                ctx.fillStyle = '#00e5ff';
                for (const [ux, uy] of det.pts) {
                    ctx.beginPath();
                    ctx.arc(ux, uy, 2, 0, Math.PI * 2);
                    ctx.fill();
                }
            }

            // Magenta centerline with white halo (distinct from GT blue line)
            ctx.strokeStyle = 'rgba(255, 255, 255, 0.9)';
            ctx.lineWidth = 5;
            ctx.lineCap = 'round';
            ctx.beginPath();
            ctx.moveTo(x1, y1);
            ctx.lineTo(x2, y2);
            ctx.stroke();

            ctx.strokeStyle = '#ff2d95';
            ctx.lineWidth = 3;
            ctx.beginPath();
            ctx.moveTo(x1, y1);
            ctx.lineTo(x2, y2);
            ctx.stroke();

            // Compact dark HUD pill at top-left
            ctx.fillStyle = 'rgba(10, 14, 22, 0.76)';
            ctx.fillRect(8, 8, 280, 74);
            ctx.font = '600 14px Inter, sans-serif';
            ctx.fillStyle = '#ffd6ec';
            ctx.fillText(`${labelTitle} 1D Seam`, 16, 27);
            ctx.font = '600 14px JetBrains Mono, monospace';
            ctx.fillStyle = '#ff6bb5';
            const sign = det.err_mm >= 0 ? '+' : '';
            ctx.fillText(`Error center: ${sign}${det.err_mm.toFixed(1)} mm`, 16, 49);
            ctx.fillStyle = '#ffb74d';
            ctx.fillText(`Seam width:   ${det.w_mm.toFixed(1)} mm (${det.n} pts)`, 16, 70);
        } else {
            ctx.fillStyle = 'rgba(10, 14, 22, 0.76)';
            ctx.fillRect(8, 8, 255, 34);
            ctx.font = '600 13px Inter, sans-serif';
            ctx.fillStyle = '#ff80ab';
            ctx.fillText(`${labelTitle} 1D Seam: no detection`, 16, 30);
        }
        ctx.restore();
    }

    if (showOracle && orcFrame) {
        drawOracleSeamOnCtx(ctx, w, h, orcFrame, enabled, det ? det.err_mm : null, '1D');
    }
}

function updateComparisonImages(fr) {
    if (!sceneCfg) return;
    const methodId = document.getElementById('compare-method-select').value;
    const method = sceneCfg.methods.find(m => m.id === methodId) || sceneCfg.methods[0];
    const hasMedian = !!method.depth_median_dir;
    const useDepth = currentChannel === 'depth' && !!(sceneCfg.gt_depth_dir && (method.depth_dir || method.depth_median_dir));
    const useMedian = useDepth && currentDepthStat === 'median' && hasMedian;
    const depthDir = useMedian ? method.depth_median_dir : method.depth_dir;
    const depthTag = useMedian ? (method.depth_median_label || 'Median') : 'Mean';

    // Update Mean / Median-Plane toggle availability & label for the active method
    const medBtn = document.querySelector('.depth-stat-btn[data-stat="median"]');
    if (medBtn) {
        medBtn.disabled = !hasMedian;
        medBtn.textContent = method.depth_median_label || 'Median / Plane';
        medBtn.title = hasMedian
            ? `Use ${method.depth_median_label || 'Median'} depth`
            : 'This method only exports expected (Mean) depth';
    }

    const seamDir = useDepth ? sceneCfg.gt_depth_seam_dir : sceneCfg.gt_rgb_seam_dir;
    const hasSeamOverlay = !!seamDir;
    const useSeamOverlay = showSeamOverlay && hasSeamOverlay;
    const seamBtn = document.getElementById('btn-seam-overlay');
    if (seamBtn) {
        seamBtn.disabled = !hasSeamOverlay;
        seamBtn.classList.toggle('active', useSeamOverlay);
    }

    const orcFrames = (oracleSeamData && Array.isArray(oracleSeamData.frames)) ? oracleSeamData.frames : null;
    const hasOracleOverlay = !!orcFrames;
    const useOracleSeam = showOracleSeam && hasOracleOverlay;
    const oracleBtn = document.getElementById('btn-oracle-seam');
    if (oracleBtn) {
        oracleBtn.disabled = !hasOracleOverlay;
        oracleBtn.classList.toggle('active', useOracleSeam);
    }

    const gtImgPath = useDepth
        ? `${useSeamOverlay ? sceneCfg.gt_depth_seam_dir : sceneCfg.gt_depth_dir}/${fr.render_name || fr.file_name}`
        : (useSeamOverlay
            ? `${sceneCfg.gt_rgb_seam_dir}/${fr.render_name || fr.file_name}`
            : `${sceneCfg.gt_dir}/${fr.file_name}`);

    // 'all_frames': one render per frame (plain image); 'val_canvas': gsplat [GT | render] canvas, held-out frames only
    const allFrames = useDepth || method.layout === 'all_frames';
    const isRenderAvailable = allFrames || fr.is_val;
    const renderImgPath = useDepth
        ? `${depthDir}/${fr.render_name || fr.file_name}`
        : (allFrames
            ? `${method.render_dir}/${fr.render_name || fr.file_name}`
            : `${method.render_dir}/val_step14999_${String(fr.val_idx).padStart(4, '0')}.png`);

    // Update RGB vs Depth labels & colorbar
    const gtBadge = document.getElementById('gt-badge-label');
    if (gtBadge) gtBadge.textContent = useDepth ? 'Ground Truth Depth (D405)' : 'Ground Truth RGB';
    const curtainGtLabel = document.getElementById('curtain-gt-label');
    if (curtainGtLabel) {
        curtainGtLabel.textContent = useDepth
            ? `◀ ${sceneCfg.gt_depth_label || 'Ground Truth Depth (D405)'}`
            : `◀ ${sceneCfg.gt_label || 'Ground Truth'}`;
    }
    const curtainRenderLabel = document.getElementById('curtain-render-label');
    if (curtainRenderLabel) {
        curtainRenderLabel.textContent = useDepth
            ? `${method.title} · ${depthTag} Depth ▶`
            : '3DGS Synthesized Novel View ▶';
    }
    const sideGtTitle = document.getElementById('side-gt-title');
    if (sideGtTitle) sideGtTitle.textContent = useDepth ? 'Ground Truth Depth (D405)' : 'Ground Truth RGB';
    const colorbar = document.getElementById('depth-colorbar');
    if (colorbar) colorbar.classList.toggle('hidden', !useDepth);

    const imgGT = document.getElementById('img-gt');
    const imgSideGT = document.getElementById('img-side-gt');
    imgGT.src = gtImgPath;
    imgSideGT.src = gtImgPath;

    const imgRendered = document.getElementById('img-rendered');
    const imgSideRender = document.getElementById('img-side-render');
    const title = document.getElementById('side-render-title');

    if (isRenderAvailable) {
        if (allFrames) {
            renderRequestId++; // cancel any pending canvas crop
            imgRendered.src = renderImgPath;
            imgSideRender.src = renderImgPath;
        } else {
            setRenderImage([imgRendered, imgSideRender], renderImgPath);
        }
        document.getElementById('curtain-container').style.display = 'block';
        const suffix = useDepth ? ` · ${depthTag} Depth` : '';
        title.textContent = `${method.title}${suffix}${fr.is_val ? ' · HELD-OUT view' : ' · training view'}`;
    } else {
        renderRequestId++;
        imgRendered.src = gtImgPath;
        imgSideRender.src = gtImgPath;
        title.textContent = 'Training View (No Test Render)';
    }

    // Diagnostics: metrics are the method's held-out-set numbers
    if (isRenderAvailable) {
        renderMetrics(method.metrics || []);
    } else {
        renderMetrics((method.metrics || []).map(([label]) => [label, 'N/A (Train)']));
    }
    document.getElementById('insight-text').innerHTML = method.insight || '';

    // Real-time HTML5 canvas overlay for rendered-depth 1D seam on the right view
    let seamKey = method.id;
    if ((method.id === '2dgs_mcmc' || method.id === '2dgs_gsplat') && currentDepthStat === 'median') {
        seamKey = `${method.id}_median`;
    } else if (method.id === 'pgsr' && currentDepthStat === 'mean') {
        seamKey = 'pgsr_mean';
    }
    const seamList = methodSeamsData ? methodSeamsData[seamKey] : null;
    const renderSeamDet = seamList ? seamList[currentFrameIdx] : null;
    const showRightSeam = useSeamOverlay && !!seamList;
    const seamTitle = (method.id === '2dgs_mcmc' || method.id === '2dgs_gsplat')
        ? `2DGS (${currentDepthStat === 'median' ? 'Median' : 'Mean'})`
        : (method.id === 'pgsr'
            ? `PGSR (${currentDepthStat === 'median' ? 'Ray-Plane' : 'Mean'})`
            : method.title);
    const orcFrame = orcFrames ? orcFrames[currentFrameIdx] : null;
    drawGtSeamCanvas('canvas-side-gt-seam', orcFrame, useOracleSeam, useSeamOverlay);
    drawGtSeamCanvas('canvas-split-gt-seam', orcFrame, useOracleSeam, useSeamOverlay);
    drawRenderSeamCanvas('canvas-side-render-seam', renderSeamDet, seamTitle, showRightSeam, orcFrame, useOracleSeam);
    drawRenderSeamCanvas('canvas-split-render-seam', renderSeamDet, seamTitle, showRightSeam, orcFrame, useOracleSeam);
}

// 7. Interactive Split Curtain Slider
function initCurtainSlider() {
    const wrapper = document.querySelector('.curtain-wrapper');
    const container = document.getElementById('curtain-container');
    const handle = document.getElementById('curtain-handle');
    let isDragging = false;

    function updateCurtain(x) {
        const rect = wrapper.getBoundingClientRect();
        let pos = (x - rect.left) / rect.width;
        pos = Math.max(0, Math.min(pos, 1));
        const pct = pos * 100;

        container.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
        handle.style.left = `${pct}%`;
    }

    wrapper.addEventListener('pointerdown', (e) => {
        isDragging = true;
        updateCurtain(e.clientX);
    });

    window.addEventListener('pointermove', (e) => {
        if (!isDragging) return;
        updateCurtain(e.clientX);
    });

    window.addEventListener('pointerup', () => {
        isDragging = false;
    });
}

// 8. UI Event Listeners
function initUIEventListeners() {
    document.getElementById('camera-select').addEventListener('change', (e) => {
        selectFrame(parseInt(e.target.value), false);
    });

    document.getElementById('timeline-slider').addEventListener('input', (e) => {
        selectFrame(parseInt(e.target.value), false);
    });

    document.getElementById('btn-snap').addEventListener('click', () => {
        snapCameraToCurrentFrame();
    });

    document.getElementById('btn-reset-view').addEventListener('click', () => resetOverview(true));

    document.getElementById('scene-select').addEventListener('change', (e) => {
        if (isPlaying) document.getElementById('btn-play').click();
        const url = new URL(window.location.href);
        url.searchParams.set('scene', e.target.value);
        window.history.replaceState(null, '', url);
        loadScene(e.target.value);
    });

    document.getElementById('btn-prev').addEventListener('click', () => {
        selectFrame(Math.max(0, currentFrameIdx - 1), false);
    });

    document.getElementById('btn-next').addEventListener('click', () => {
        if (sceneData) {
            selectFrame(Math.min(sceneData.frames.length - 1, currentFrameIdx + 1), false);
        }
    });

    // WASD fly controls for the 3D viewport
    const isTextField = (el) => el.tagName === 'TEXTAREA' || (el.tagName === 'INPUT' && el.type === 'text');
    window.addEventListener('keydown', (e) => {
        flyFast = e.shiftKey;
        if (!FLY_KEYS.includes(e.code) || isTextField(e.target) || e.ctrlKey || e.metaKey || e.altKey) return;
        e.preventDefault(); // stop <select> type-ahead from changing the frame
        flyKeys.add(e.code);
    });
    window.addEventListener('keyup', (e) => {
        flyFast = e.shiftKey;
        flyKeys.delete(e.code);
    });
    window.addEventListener('blur', () => flyKeys.clear());

    // Hide / show the floating viewport panels (layers + telemetry)
    function toggleViewportUI() {
        const hidden = document.querySelector('.viewport-overlay').classList.toggle('ui-hidden');
        document.getElementById('btn-toggle-ui').textContent = hidden ? '👁 Show UI' : '👁 Hide UI';
    }
    document.getElementById('btn-toggle-ui').addEventListener('click', toggleViewportUI);
    window.addEventListener('keydown', (e) => {
        if (isTextField(e.target) || e.ctrlKey || e.metaKey || e.altKey) return;
        if (e.code === 'KeyH') {
            toggleViewportUI();
        } else if (e.code === 'KeyO') {
            const oracleBtn = document.getElementById('btn-oracle-seam');
            if (oracleBtn && !oracleBtn.disabled) oracleBtn.click();
        }
    });

    // Keyboard Arrow navigation
    window.addEventListener('keydown', (e) => {
        if (e.key === 'ArrowLeft') {
            selectFrame(Math.max(0, currentFrameIdx - 1), false);
        } else if (e.key === 'ArrowRight') {
            if (sceneData) {
                selectFrame(Math.min(sceneData.frames.length - 1, currentFrameIdx + 1), false);
            }
        } else if (e.key === ' ' || e.key === 'Spacebar') {
            togglePlay();
        }
    });

    // Play / Pause
    document.getElementById('btn-play').addEventListener('click', togglePlay);

    function togglePlay() {
        isPlaying = !isPlaying;
        const btn = document.getElementById('btn-play');
        if (isPlaying) {
            btn.textContent = '⏸ Pause';
            btn.classList.add('btn-highlight');
            playInterval = setInterval(() => {
                if (!sceneData) return;
                const next = (currentFrameIdx + 1) % sceneData.frames.length;
                selectFrame(next, false);
            }, 100);
        } else {
            btn.textContent = '▶ Play';
            btn.classList.remove('btn-highlight');
            clearInterval(playInterval);
        }
    }

    // Channel Mode Tabs (RGB vs Depth)
    document.querySelectorAll('.channel-btn').forEach(btn => {
        btn.addEventListener('click', (e) => {
            if (e.currentTarget.disabled) return;
            setChannelMode(e.currentTarget.getAttribute('data-channel'), true);
        });
    });

    // Depth Statistic Tabs (Mean vs Median / Ray-Plane)
    document.querySelectorAll('.depth-stat-btn').forEach(btn => {
        btn.addEventListener('click', (e) => {
            if (e.currentTarget.disabled) return;
            setDepthStat(e.currentTarget.getAttribute('data-stat'), true);
        });
    });

    // Paper 1D Seam Overlay Toggle (on GT & Render)
    document.getElementById('btn-seam-overlay')?.addEventListener('click', (e) => {
        if (e.currentTarget.disabled) return;
        showSeamOverlay = !showSeamOverlay;
        if (sceneData) updateComparisonImages(sceneData.frames[currentFrameIdx]);
    });

    // 3D Weld-Plane Oracle Seam Overlay Toggle (on GT & Render)
    document.getElementById('btn-oracle-seam')?.addEventListener('click', (e) => {
        if (e.currentTarget.disabled) return;
        showOracleSeam = !showOracleSeam;
        if (sceneData) updateComparisonImages(sceneData.frames[currentFrameIdx]);
    });

    // View Mode Tabs
    document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.addEventListener('click', (e) => {
            document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
            e.target.classList.add('active');
            const mode = e.target.getAttribute('data-mode');
            if (mode === 'split') {
                document.getElementById('split-curtain-view').classList.add('active');
                document.getElementById('side-by-side-view').classList.remove('active');
            } else {
                document.getElementById('split-curtain-view').classList.remove('active');
                document.getElementById('side-by-side-view').classList.add('active');
            }
        });
    });

    // Method Select (synced with 3D Splat Model dropdown when ids match)
    document.getElementById('compare-method-select').addEventListener('change', (e) => {
        const methodId = e.target.value;
        if (sceneData) {
            updateComparisonImages(sceneData.frames[currentFrameIdx]);
        }
        if (sceneCfg && sceneCfg.models) {
            const match = sceneCfg.models.find(m => m.id === methodId);
            const modelSel = document.getElementById('splat-model-select');
            if (match && modelSel && modelSel.value !== match.file) {
                modelSel.value = match.file;
                loadSplatModel(match.file);
            }
        }
    });

    // Layer Toggles
    document.getElementById('toggle-splats')?.addEventListener('change', (e) => {
        if (dropInViewer) dropInViewer.visible = e.target.checked;
        const sub = document.getElementById('splat-sub-controls');
        if (sub) sub.style.display = e.target.checked ? 'flex' : 'none';
    });

    document.getElementById('splat-model-select')?.addEventListener('change', (e) => {
        const file = e.target.value;
        loadSplatModel(file);
        if (sceneCfg && sceneCfg.models && sceneCfg.methods) {
            const model = sceneCfg.models.find(m => m.file === file);
            const methodSel = document.getElementById('compare-method-select');
            if (model && model.id && methodSel && sceneCfg.methods.some(m => m.id === model.id) && methodSel.value !== model.id) {
                methodSel.value = model.id;
                if (sceneData) updateComparisonImages(sceneData.frames[currentFrameIdx]);
            }
        }
    });

    document.getElementById('splat-size-slider')?.addEventListener('input', (e) => {
        const val = parseFloat(e.target.value);
        if (dropInViewer && dropInViewer.viewer && dropInViewer.viewer.splatMesh) {
            dropInViewer.viewer.splatMesh.setSplatScale(val);
        }
        const valLabel = document.getElementById('splat-size-val');
        if (valLabel) valLabel.textContent = `${val.toFixed(1)}x`;
    });

    // LiDAR Point Cloud Toggle & Point Size
    document.getElementById('toggle-lidar')?.addEventListener('change', (e) => {
        const checked = e.target.checked;
        const sub = document.getElementById('lidar-sub-controls');
        if (sub) sub.style.display = checked ? 'flex' : 'none';
        if (lidarPointsObj) {
            lidarPointsObj.visible = checked;
        } else if (checked && sceneCfg && sceneCfg.lidar_ply) {
            loadLidarCloud(sceneCfg.lidar_ply, sceneLoadToken);
        }
    });

    document.getElementById('lidar-size-slider')?.addEventListener('input', (e) => {
        const val = parseFloat(e.target.value);
        if (lidarPointsObj && lidarPointsObj.material) {
            lidarPointsObj.material.size = val;
            lidarPointsObj.material.needsUpdate = true;
        }
        const valLabel = document.getElementById('lidar-size-val');
        if (valLabel) valLabel.textContent = `${val.toFixed(1)}px`;
    });

    // PGSR Surface Mesh Toggle & Shading Style
    document.getElementById('toggle-pgsr-mesh')?.addEventListener('change', (e) => {
        const checked = e.target.checked;
        const sub = document.getElementById('mesh-sub-controls');
        if (sub) sub.style.display = checked ? 'flex' : 'none';
        if (pgsrMeshObj) {
            pgsrMeshObj.visible = checked;
        } else if (checked && sceneCfg && sceneCfg.pgsr_mesh_ply) {
            loadPgsrMesh(sceneCfg.pgsr_mesh_ply, sceneLoadToken);
        }
    });

    document.getElementById('mesh-style-select')?.addEventListener('change', (e) => {
        const style = e.target.value;
        if (pgsrMeshObj && pgsrMeshMaterials && pgsrMeshMaterials[style]) {
            pgsrMeshObj.material = pgsrMeshMaterials[style];
            pgsrMeshObj.material.needsUpdate = true;
        }
    });

    document.getElementById('toggle-oracle-3d')?.addEventListener('change', (e) => {
        if (oracleCurveObj) oracleCurveObj.visible = e.target.checked;
    });

    document.getElementById('toggle-frustums').addEventListener('change', (e) => {
        if (frustumGroup) frustumGroup.visible = e.target.checked;
    });

    document.getElementById('toggle-trajectory').addEventListener('change', (e) => {
        if (trajectoryLine) trajectoryLine.visible = e.target.checked;
    });

    document.getElementById('toggle-plate').addEventListener('change', (e) => {
        if (plateMesh) plateMesh.visible = e.target.checked;
    });
}

// Start
init();
