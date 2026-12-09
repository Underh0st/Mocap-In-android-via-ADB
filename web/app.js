import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

window.__mocapLoaded = true;
const $ = (id) => document.getElementById(id);

const BONES = [
  ['Hips', null, 'Spine'], ['Spine', 'Hips', 'Spine1'], ['Spine1', 'Spine', 'Neck'],
  ['Neck', 'Spine1', 'Head'], ['Head', 'Neck', 'HeadTop'],
  ['LeftShoulder', 'Spine1', 'LeftArm'], ['LeftArm', 'LeftShoulder', 'LeftForeArm'],
  ['LeftForeArm', 'LeftArm', 'LeftHand'], ['LeftHand', 'LeftForeArm', 'LeftHandEnd'],
  ['RightShoulder', 'Spine1', 'RightArm'], ['RightArm', 'RightShoulder', 'RightForeArm'],
  ['RightForeArm', 'RightArm', 'RightHand'], ['RightHand', 'RightForeArm', 'RightHandEnd'],
  ['LeftUpLeg', 'Hips', 'LeftLeg'], ['LeftLeg', 'LeftUpLeg', 'LeftFoot'],
  ['LeftFoot', 'LeftLeg', 'LeftToeBase'], ['LeftToeBase', 'LeftFoot', 'LeftToeEnd'],
  ['RightUpLeg', 'Hips', 'RightLeg'], ['RightLeg', 'RightUpLeg', 'RightFoot'],
  ['RightFoot', 'RightLeg', 'RightToeBase'], ['RightToeBase', 'RightFoot', 'RightToeEnd'],
];
const FINGERS = ['Thumb', 'Index', 'Middle', 'Ring', 'Pinky'];
const BODY_COUNT = BONES.length;
for (const side of ['Left', 'Right']) for (const f of FINGERS) for (const i of [1, 2, 3]) {
  BONES.push([`${side}Hand${f}${i}`, i === 1 ? `${side}Hand` : `${side}Hand${f}${i - 1}`, `${side}Hand${f}${i + 1}`]);
}
const TAIL = Object.fromEntries(BONES.map(b => [b[0], b[2]]));
const REST = {
  Hips: [0, 1.0, 0], Spine: [0, 1.1, 0], Spine1: [0, 1.3, 0], Neck: [0, 1.5, 0], Head: [0, 1.6, 0],
  HeadTop: [0, 1.78, 0], LeftShoulder: [0.03, 1.45, 0], LeftArm: [0.18, 1.45, 0],
  LeftForeArm: [0.46, 1.45, 0], LeftHand: [0.72, 1.45, 0], LeftHandEnd: [0.82, 1.45, 0],
  LeftUpLeg: [0.1, 0.95, 0], LeftLeg: [0.1, 0.52, 0], LeftFoot: [0.1, 0.08, 0],
  LeftToeBase: [0.1, 0.01, 0.13], LeftToeEnd: [0.1, 0.01, 0.2],
};
{
  const W = [0.72, 1.45, 0];
  const FR = { Index: [[0.095, 0, 0.030], [0.040, 0.025, 0.020]], Middle: [[0.097, 0, 0.008], [0.045, 0.028, 0.022]],
    Ring: [[0.092, 0, -0.013], [0.042, 0.027, 0.021]], Pinky: [[0.085, 0, -0.032], [0.032, 0.020, 0.018]] };
  for (const [f, [b, lens]] of Object.entries(FR)) {
    let p = [W[0] + b[0], W[1] + b[1], W[2] + b[2]];
    REST[`LeftHand${f}1`] = p;
    lens.forEach((L, i) => { p = [p[0] + L, p[1], p[2]]; REST[`LeftHand${f}${i + 2}`] = p; });
  }
  const n = Math.hypot(0.7, 0.15, 0.7), d = [0.7 / n, -0.15 / n, 0.7 / n];
  let p = [W[0] + 0.022, W[1] - 0.008, W[2] + 0.022];
  REST.LeftHandThumb1 = p;
  [0.040, 0.032, 0.026].forEach((L, i) => { p = [p[0] + d[0] * L, p[1] + d[1] * L, p[2] + d[2] * L]; REST[`LeftHandThumb${i + 2}`] = p; });
}
for (const k of Object.keys(REST)) if (k.startsWith('Left')) {
  const [x, y, z] = REST[k]; REST['Right' + k.slice(4)] = [-x, y, z];
}
const V = (a) => new THREE.Vector3(a[0], a[1], a[2]);
const canonDir = (b) => V(REST[TAIL[b]]).sub(V(REST[b])).normalize();

const canvas = $('three');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.1;
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x14171d);
scene.fog = new THREE.Fog(0x14171d, 6, 14);
const camera = new THREE.PerspectiveCamera(45, 1, 0.05, 100);
camera.position.set(0, 1.3, 3.6);
const controls = new OrbitControls(camera, canvas);
controls.target.set(0, 0.95, 0);
controls.update();
scene.add(new THREE.HemisphereLight(0xcfe3ff, 0x2a2420, 1.1));
const sun = new THREE.DirectionalLight(0xffffff, 1.6);
sun.position.set(2, 4, 3);
sun.castShadow = true;
sun.shadow.mapSize.set(1024, 1024);
scene.add(sun);
const floor = new THREE.Mesh(new THREE.CircleGeometry(4, 48), new THREE.MeshStandardMaterial({ color: 0x1d222b }));
floor.rotation.x = -Math.PI / 2;
floor.receiveShadow = true;
scene.add(floor);
const grid = new THREE.GridHelper(8, 16, 0x3ec6ff, 0x2a3140);
grid.material.opacity = 0.35; grid.material.transparent = true;
scene.add(grid);

function resize() {
  const r = canvas.parentElement.getBoundingClientRect();
  renderer.setSize(r.width, r.height, false);
  camera.aspect = r.width / r.height;
  camera.updateProjectionMatrix();
}
addEventListener('resize', resize);
resize();

function buildDemoCharacter() {
  const root = new THREE.Group();
  root.name = 'DemoCharacter';
  const bones = {};
  const matBody = new THREE.MeshStandardMaterial({ color: 0xd9dde6, roughness: 0.55, metalness: 0.05 });
  const matJoint = new THREE.MeshStandardMaterial({ color: 0x3ec6ff, roughness: 0.3, emissive: 0x0a2a38 });
  const matLeft = new THREE.MeshStandardMaterial({ color: 0xf0a44b, roughness: 0.5 });
  const radius = { Hips: 0.11, Spine: 0.12, Spine1: 0.14, Neck: 0.05, LeftShoulder: 0.05, RightShoulder: 0.05,
    LeftArm: 0.055, RightArm: 0.055, LeftForeArm: 0.045, RightForeArm: 0.045, LeftHand: 0.04, RightHand: 0.04,
    LeftUpLeg: 0.075, RightUpLeg: 0.075, LeftLeg: 0.06, RightLeg: 0.06, LeftFoot: 0.045, RightFoot: 0.045,
    LeftToeBase: 0.035, RightToeBase: 0.035 };
  for (const [name, parent] of BONES) {
    const b = new THREE.Bone();
    b.name = name;
    const p = parent ? V(REST[name]).sub(V(REST[parent])) : V(REST[name]);
    b.position.copy(p);
    (parent ? bones[parent] : root).add(b);
    bones[name] = b;
  }
  for (const [name] of BONES) {
    const b = bones[name];
    const d = V(REST[TAIL[name]]).sub(V(REST[name]));
    const len = d.length();
    if (name === 'Head') {
      const head = new THREE.Mesh(new THREE.SphereGeometry(0.11, 24, 16), matBody);
      head.position.copy(d.clone().multiplyScalar(0.45));
      head.castShadow = true;
      b.add(head);
      const nose = new THREE.Mesh(new THREE.ConeGeometry(0.025, 0.06, 12), matJoint);
      nose.position.set(0, 0.08, 0.11); nose.rotation.x = Math.PI / 2;
      b.add(nose);
      continue;
    }
    const r = radius[name] ?? (name.includes('Hand') ? (name.includes('Thumb') ? 0.011 : 0.009) : 0.05);
    const geo = new THREE.CapsuleGeometry(r, Math.max(0.001, len - r * 1.2), 6, 14);
    const mat = name.startsWith('Left') ? matLeft : matBody;
    const m = new THREE.Mesh(geo, mat);
    m.position.copy(d.clone().multiplyScalar(0.5));
    m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.clone().normalize());
    m.castShadow = true;
    b.add(m);
    const j = new THREE.Mesh(new THREE.SphereGeometry(r * 0.75, 12, 8), matJoint);
    b.add(j);
  }
  return { root, bones };
}

const ALIASES = {
  Hips: ['hips', 'pelvis', 'hip', 'root_hips'], Spine: ['spine', 'spine01', 'spine_01', 'abdomen'],
  Spine1: ['spine1', 'spine2', 'chest', 'spine02', 'spine_02', 'spine03', 'spine_03', 'upperchest'],
  Neck: ['neck', 'neck01', 'neck_01'], Head: ['head'],
  LeftShoulder: ['leftshoulder', 'clavicle_l', 'claviclel', 'shoulder_l', 'shoulderl', 'l_clavicle'],
  LeftArm: ['leftarm', 'upperarm_l', 'upperarml', 'leftupperarm', 'l_upperarm'],
  LeftForeArm: ['leftforearm', 'lowerarm_l', 'lowerarml', 'leftlowerarm', 'l_forearm'],
  LeftHand: ['lefthand', 'hand_l', 'handl', 'l_hand'],
  LeftUpLeg: ['leftupleg', 'thigh_l', 'thighl', 'leftupperleg', 'l_thigh'],
  LeftLeg: ['leftleg', 'calf_l', 'calfl', 'leftlowerleg', 'l_calf', 'shin_l'],
  LeftFoot: ['leftfoot', 'foot_l', 'footl', 'l_foot'],
  LeftToeBase: ['lefttoebase', 'ball_l', 'balll', 'lefttoes', 'toe_l', 'l_toe'],
};
for (const k of Object.keys(ALIASES)) if (k.startsWith('Left')) {
  ALIASES['Right' + k.slice(4)] = ALIASES[k].map(a => a.replace('left', 'right').replace(/_l$/, '_r')
    .replace(/l$/, 'r').replace(/^l_/, 'r_'));
}
const norm = (s) => s.toLowerCase().replace(/^mixamorig\d*[:_]?/, '').replace(/^(def|bip\d*|armature)[-_ .]?/, '')
  .replace(/[\s.:-]/g, '_');

function autoMap(root) {
  const bones = [];
  root.traverse(o => { if (o.isBone) bones.push(o); });
  const map = {};
  for (const canon of Object.keys(ALIASES)) {
    const wanted = ALIASES[canon].map(a => a.replace(/_/g, ''));
    const hit = bones.find(b => wanted.includes(norm(b.name).replace(/_/g, '')))
      ?? bones.find(b => norm(b.name) === canon.toLowerCase());
    if (hit && !Object.values(map).includes(hit)) map[canon] = hit;
  }
  const FKEY = { Thumb: /thumb/i, Index: /index|pointer/i, Middle: /middle/i, Ring: /ring/i, Pinky: /pinky|little/i };
  for (const side of ['Left', 'Right']) {
    const hand = map[side + 'Hand'];
    if (!hand) continue;
    for (const [f, re] of Object.entries(FKEY)) {
      const isF = (o) => o.isBone && re.test(o.name) && !/metacarpal|palm/i.test(o.name);
      let start = null;
      const queue = [...hand.children];
      while (queue.length && !start) { const o = queue.shift(); if (isF(o)) start = o; else queue.push(...o.children); }
      for (let i = 1, c = start; i <= 3 && c; i++) {
        map[`${side}Hand${f}${i}`] = c;
        c = c.children.find(isF);
      }
    }
  }
  const chest = [map.Neck, map.LeftShoulder, map.RightShoulder].map(b => b?.parent).find(b => b?.isBone);
  if (chest && map.Hips && chest !== map.Hips) {
    const chain = [];
    for (let c = chest; c && c !== map.Hips; c = c.parent) chain.unshift(c);
    if (chain[0]?.parent === map.Hips) {
      map.Spine1 = chest;
      if (chain.length >= 2) map.Spine = chain[0]; else delete map.Spine;
    }
  }
  return map;
}

class RigDriver {
  constructor(root, map) {
    this.root = root;
    this.map = map;
    root.updateMatrixWorld(true);
    this.byObj = new Map(Object.entries(map).map(([k, o]) => [o, k]));
    this.info = {};
    const wp = (o) => o.getWorldPosition(new THREE.Vector3());
    for (const [canon, bone] of Object.entries(map)) {
      const restWorld = bone.getWorldQuaternion(new THREE.Quaternion());
      const head = wp(bone);
      let tail = map[TAIL[canon]] ? wp(map[TAIL[canon]]) : null;
      if (!tail) {
        let kids = bone.children.filter(c => c.isBone);
        const noThumb = kids.filter(c => !/thumb/i.test(c.name));
        if (noThumb.length) kids = noThumb;
        if (kids.length) tail = kids.map(wp).reduce((a, b) => a.add(b), new THREE.Vector3()).divideScalar(kids.length);
        else if (bone.parent?.isBone) tail = head.clone().multiplyScalar(2).sub(wp(bone.parent));
      }
      const corr = new THREE.Quaternion();
      if (tail) {
        const dir = tail.sub(head);
        if (dir.lengthSq() > 1e-10) corr.setFromUnitVectors(dir.normalize(), canonDir(canon));
      }
      this.info[canon] = { restWorld, corr };
    }
    this.all = [];
    root.traverse(o => { if (o.isBone) this.all.push({ o, restLocal: o.quaternion.clone(),
      restWorld: o.getWorldQuaternion(new THREE.Quaternion()) }); });
    this.blend = new Map();
    if (map.Spine && map.Spine1) {
      const mids = [];
      for (let c = map.Spine1.parent; c && c !== map.Spine; c = c.parent) mids.unshift(c);
      if (mids.length && mids[0].parent === map.Spine) mids.forEach((b, i) => this.blend.set(b, (i + 1) / (mids.length + 1)));
    }
    const mnorm = (n) => n.toLowerCase().replace(/^.*[.:|]/, '').replace(/^(arkit|bs|blendshape\d*)_?/, '').replace(/[_\s-]/g, '');
    this.morphs = new Map();
    root.traverse(o => {
      if (!o.isMesh || !o.morphTargetDictionary) return;
      for (const [n, i] of Object.entries(o.morphTargetDictionary)) {
        const k = mnorm(n);
        if (!this.morphs.has(k)) this.morphs.set(k, []);
        this.morphs.get(k).push([o, i]);
      }
    });
    this.mnorm = mnorm;
    const hips = map.Hips;
    this.hipsRestLocal = hips ? hips.position.clone() : null;
    this.hipsRestWorld = hips ? wp(hips) : null;
    const box = new THREE.Box3().setFromObject(root);
    this.groundY = isFinite(box.min.y) ? box.min.y : 0;
    this.scale = hips ? Math.max(0.05, this.hipsRestWorld.y - this.groundY) / 1.0 : 1;
  }

  apply(msg) {
    const delta = {};
    for (const canon of Object.keys(this.info)) {
      const r = msg.rot[canon];
      if (r) delta[canon] = new THREE.Quaternion(r[0], r[1], r[2], r[3]).multiply(this.info[canon].corr);
    }
    const world = new Map();
    for (const { o, restLocal, restWorld } of this.all) {
      let pw = world.get(o.parent);
      if (!pw) pw = o.parent.getWorldQuaternion(new THREE.Quaternion());
      const canon = this.byObj.get(o);
      let w;
      if (canon && delta[canon]) {
        w = delta[canon].clone().multiply(this.info[canon].restWorld);
      } else if (this.blend.has(o) && delta.Spine && delta.Spine1) {
        w = delta.Spine.clone().slerp(delta.Spine1, this.blend.get(o)).multiply(restWorld);
      } else {
        w = pw.clone().multiply(restLocal);
      }
      o.quaternion.copy(pw.clone().invert().multiply(w));
      world.set(o, w);
    }
    if (msg.face && this.morphs.size) {
      for (const [n, v] of Object.entries(msg.face)) {
        for (const [o, i] of this.morphs.get(this.mnorm(n)) || []) o.morphTargetInfluences[i] = v;
      }
    }
    const hips = this.map.Hips;
    if (hips && msg.root) {
      const d = V(msg.root).sub(V(REST.Hips)).multiplyScalar(this.scale);
      const target = this.hipsRestWorld.clone().add(d);
      hips.parent.updateMatrixWorld(true);
      hips.position.copy(hips.parent.worldToLocal(target));
    }
  }

  relax(k) {
    for (const { o, restLocal } of this.all) o.quaternion.slerp(restLocal, k);
    for (const list of this.morphs.values()) for (const [o, i] of list) o.morphTargetInfluences[i] *= 1 - k;
    if (this.map.Hips) this.map.Hips.position.lerp(this.hipsRestLocal, k);
  }

  reset() {
    for (const { o, restLocal } of this.all) o.quaternion.copy(restLocal);
    if (this.map.Hips) this.map.Hips.position.copy(this.hipsRestLocal);
  }
}

let character = null;
let driver = null;
function setCharacter(root, map, label) {
  if (character) scene.remove(character);
  character = root;
  scene.add(root);
  root.traverse(o => { if (o.isMesh) { o.castShadow = true; o.frustumCulled = false; } });
  driver = new RigDriver(root, map);
  const body = BONES.slice(0, BODY_COUNT).map(b => b[0]);
  const missing = body.filter(b => !map[b]);
  const fingers = BONES.slice(BODY_COUNT).filter(b => map[b[0]]).length;
  const info = `${label}: ${body.length - missing.length} huesos de cuerpo + ${fingers}/30 de dedos` +
    (missing.length ? ` (sin: ${missing.join(', ')})` : '') +
    (driver.morphs.size ? ` · ${driver.morphs.size} expresiones (blendshapes)` : ' · sin blendshapes de cara');
  setMessage(info);
  $('charinfo').textContent = info;
}
window.__mocap = { get driver() { return driver; }, get character() { return character; }, THREE, camera, controls };
function loadDemo() {
  const { root, bones } = buildDemoCharacter();
  setCharacter(root, bones, 'Maniquí demo');
}
loadDemo();

$('demo').onclick = loadDemo;

function fitCharacter(root, targetHeight = 1.7) {
  root.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(root);
  const h = box.max.y - box.min.y;
  if (h > 1e-6 && isFinite(h)) root.scale.multiplyScalar(targetHeight / h);
  root.updateMatrixWorld(true);
  const b2 = new THREE.Box3().setFromObject(root);
  root.position.y -= b2.min.y;
  root.position.x -= (b2.min.x + b2.max.x) / 2;
  root.position.z -= (b2.min.z + b2.max.z) / 2;
  root.updateMatrixWorld(true);
}

function toStandard(m) {
  if (!m || !(m.isMeshPhongMaterial || m.isMeshLambertMaterial)) return m;
  const s = new THREE.MeshStandardMaterial({
    name: m.name, map: m.map, normalMap: m.normalMap ?? null, alphaMap: m.alphaMap ?? null,
    emissive: m.emissive, emissiveMap: m.emissiveMap ?? null, aoMap: m.aoMap ?? null,
    color: m.map ? new THREE.Color(0xffffff) : m.color, transparent: m.transparent, opacity: m.opacity,
    alphaTest: m.alphaTest, side: m.side, roughness: 0.78, metalness: 0.0,
  });
  m.dispose();
  return s;
}

function useLoaded(root, label) {
  root.traverse(o => {
    if (o.isMesh) {
      o.material = Array.isArray(o.material) ? o.material.map(toStandard) : toStandard(o.material);
      const mats = Array.isArray(o.material) ? o.material : [o.material];
      mats.forEach(m => { if (m && m.map) m.map.colorSpace = THREE.SRGBColorSpace; });
    }
  });
  const map = autoMap(root);
  if (!map.Hips) { setMessage(`${label}: no se encontraron huesos humanoides`); return; }
  fitCharacter(root);
  setCharacter(root, map, label);
  localStorage.setItem('mocap.character', label);
}

async function loadCharacterUrl(url, label) {
  setMessage(`Cargando ${label}…`);
  $('charinfo').textContent = `Cargando ${label}…`;
  try {
    if (/\.fbx$/i.test(url)) {
      const { FBXLoader } = await import('three/addons/loaders/FBXLoader.js');
      useLoaded(await new FBXLoader().loadAsync(url), label);
    } else {
      useLoaded((await new GLTFLoader().loadAsync(url)).scene, label);
    }
  } catch (err) { setMessage(`Error cargando ${label}: ${err.message}`); }
}

$('glb').onchange = async (e) => {
  const f = e.target.files[0];
  if (!f) return;
  const buf = await f.arrayBuffer();
  try {
    if (/\.fbx$/i.test(f.name)) {
      const { FBXLoader } = await import('three/addons/loaders/FBXLoader.js');
      useLoaded(new FBXLoader().parse(buf, ''), f.name);
    } else {
      new GLTFLoader().parse(buf, '', (g) => useLoaded(g.scene, f.name), (err) => setMessage('Error: ' + err.message));
    }
  } catch (err) { setMessage(`Error cargando ${f.name}: ${err.message}`); }
};

async function refreshCharacters() {
  const list = await api('/api/characters');
  const sel = $('charlist');
  sel.innerHTML = '<option value="">Maniquí demo</option>' + list.map(c =>
    `<option value="${c.url}">${c.name} (${c.format.toUpperCase()})</option>`).join('');
  sel.onchange = () => sel.value ? loadCharacterUrl(sel.value, sel.selectedOptions[0].textContent) : loadDemo();
  const last = localStorage.getItem('mocap.character');
  const opt = [...sel.options].find(o => o.textContent === last && o.value);
  if (opt) { sel.value = opt.value; loadCharacterUrl(opt.value, last); }
}

const skelGroup = new THREE.Group();
scene.add(skelGroup);
const skelGeom = new THREE.BufferGeometry();
skelGeom.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(BONES.length * 6), 3));
const skelLines = new THREE.LineSegments(skelGeom, new THREE.LineBasicMaterial({ color: 0x46d483, depthTest: false }));
skelLines.renderOrder = 10;
skelGroup.add(skelLines);
skelGroup.position.x = 1.2;
skelGroup.visible = false;
$('show_skel').onchange = (e) => { skelGroup.visible = e.target.checked; };
function updateSkeleton(joints) {
  if (!skelGroup.visible || !joints) return;
  const a = skelGeom.attributes.position.array;
  BONES.forEach(([b], i) => {
    const p = joints[b], q = joints[TAIL[b]];
    if (!p || !q) return;
    a.set(p, i * 6); a.set(q, i * 6 + 3);
  });
  skelGeom.attributes.position.needsUpdate = true;
  skelGeom.computeBoundingSphere();
}

let lastPose = null;
let poseCount = 0;
function connectWS() {
  const ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.type === 'pose') { lastPose = msg; poseCount++; }
    else if (msg.type === 'calib') onCalib(msg);
    else if (msg.type === 'record') refreshRecordings();
  };
  ws.onclose = () => setTimeout(connectWS, 1000);
}
connectWS();

let lastPoseAt = 0, lastFrameAt = performance.now();
function animate() {
  requestAnimationFrame(animate);
  const now = performance.now(), dt = Math.min(0.1, (now - lastFrameAt) / 1000);
  lastFrameAt = now;
  if (lastPose && driver) {
    driver.apply(lastPose);
    updateSkeleton(lastPose.joints);
    lastPose = null;
    lastPoseAt = now;
  } else if (driver && lastPoseAt && now - lastPoseAt > 800) {
    driver.relax(1 - Math.exp(-dt * 3));
  }
  renderer.render(scene, camera);
}
animate();

const cd = $('countdown');
function onCalib(msg) {
  if (msg.phase === 'collect') {
    cd.classList.remove('hidden');
    cd.innerHTML = '¡Quieto!<small>midiendo…</small>';
  } else if (msg.phase === 'countdown') {
    cd.classList.remove('hidden');
    cd.innerHTML = `T-POSE<small>${msg.waiting || 'Ponte en T-pose · palmas abajo'} (${Math.ceil(msg.left)} s)</small>`;
  } else if (msg.phase === 'done') {
    cd.innerHTML = msg.ok ? `✔<small>${msg.message}</small>` : `✖<small>${msg.message}</small>`;
    setTimeout(() => cd.classList.add('hidden'), 2500);
  }
}

const api = (path, body) => fetch(path, body === undefined ? {} : {
  method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
}).then(r => r.json());
function setMessage(t) { $('message').textContent = t; }

async function refreshDevices() {
  $('devinfo').textContent = 'Buscando…';
  const d = await api('/api/devices');
  const sel = $('device');
  const cur = sel.value;
  sel.innerHTML = '<option value="">(primer dispositivo)</option>' + d.devices.map(x =>
    `<option value="${x.serial}">${x.model || x.serial} · ${x.state}</option>`).join('');
  sel.value = cur;
  const notes = [];
  notes.push(d.adb ? `adb: ${d.adb}` : '⚠ adb no encontrado');
  notes.push(d.scrcpy_server ? `scrcpy-server v${d.scrcpy_version ?? '?'}` : '⚠ scrcpy-server no encontrado (tools/download_assets.py)');
  if (d.devices.some(x => x.state === 'unauthorized')) notes.push('⚠ Acepta la depuración USB en el teléfono');
  if (!d.devices.length) notes.push('Sin dispositivos: conecta el USB y activa la depuración USB');
  $('devinfo').innerHTML = notes.join('<br>');
}
$('refresh').onclick = refreshDevices;

function syncSourceFields() {
  const src = $('source').value;
  document.querySelectorAll('[data-for]').forEach(el => {
    el.classList.toggle('hidden', !el.dataset.for.split(' ').includes(src));
  });
}
$('source').onchange = syncSourceFields;

$('start').onclick = async () => {
  await api('/api/start', {
    source: $('source').value, serial: $('device').value, camera_facing: $('facing').value,
    max_size: +$('maxsize').value, rotate: +$('rotate').value, webcam_index: +$('webcam').value,
    file_path: $('filepath').value,
  });
};
$('stop').onclick = () => api('/api/stop', {});
$('rotate').onchange = () => api('/api/config', { capture: { rotate: +$('rotate').value } });
$('auto_rotate').onchange = () => api('/api/config', { capture: { auto_rotate: $('auto_rotate').checked } });
$('calibrate').onclick = () => api('/api/calibrate', {});

let recording = false;
$('rec').onclick = async () => {
  if (!recording) await api('/api/record/start', {});
  else {
    const r = await api('/api/record/stop', {});
    setMessage(r.ok ? `Guardado ${r.bvh}` : 'Grabación vacía');
  }
  refreshRecordings();
};

const fileLink = (f, label, fmt, npz) => f ? `<a href="/recordings/${f}">${label}</a>`
  : `<button data-export="${fmt}" data-file="${npz}" title="Generar ${label}">+${label}</button>`;

async function refreshRecordings() {
  const list = await api('/api/recordings');
  $('recordings').innerHTML = list.map(r => `<div class="item">
      <span class="name" title="${r.name}">${r.name}</span>
      ${r.bvh ? `<a href="/recordings/${r.bvh}">BVH</a>` : ''}
      ${fileLink(r.fbx, 'FBX', 'fbx', r.npz)}
      ${fileLink(r.unity, 'Unity', 'unity', r.npz)}
      <button data-replay="${r.npz}">▶</button></div>`).join('') || '<div class="hint">Sin grabaciones</div>';
  $('recordings').querySelectorAll('[data-replay]').forEach(b => {
    b.onclick = () => api('/api/replay', { file: b.dataset.replay });
  });
  $('recordings').querySelectorAll('[data-export]').forEach(b => {
    b.onclick = async () => {
      b.disabled = true;
      b.textContent = '…';
      const r = await api('/api/export', { file: b.dataset.file, format: b.dataset.export });
      if (!r.ok) setMessage(r.error);
      refreshRecordings();
    };
  });
}

let clips = [];
function showClipMeta() {
  const c = clips.find(x => x.name === $('cliplist').value);
  $('clipmeta').textContent = !c ? '' : c.error ? `No se puede leer: ${c.error}` :
    `${c.width}×${c.height} · ${c.fps} fps · ${c.duration.toFixed(1)} s · ${c.size_mb} MB`;
}
async function refreshClips(select) {
  clips = await api('/api/clips');
  const sel = $('cliplist');
  const cur = select || sel.value;
  sel.innerHTML = clips.length ? clips.map(c => `<option value="${c.name}">${c.name}</option>`).join('')
    : '<option value="">(sin clips)</option>';
  if (cur && clips.some(c => c.name === cur)) sel.value = cur;
  showClipMeta();
}
$('cliplist').onchange = showClipMeta;

function setBar(id, frac) {
  $(id).classList.toggle('hidden', frac === null);
  if (frac !== null) $(id).firstElementChild.style.width = `${Math.round(frac * 100)}%`;
}

$('clipfile').onchange = () => {
  const f = $('clipfile').files[0];
  if (!f) return;
  const fd = new FormData();
  fd.append('file', f);
  const xhr = new XMLHttpRequest();
  xhr.open('POST', '/api/clips/upload');
  xhr.upload.onprogress = e => { if (e.lengthComputable) setBar('clipupload', e.loaded / e.total); };
  xhr.onload = () => {
    setBar('clipupload', null);
    $('clipfile').value = '';
    if (xhr.status !== 200) { setMessage(`Error al subir: ${xhr.responseText}`); return; }
    const r = JSON.parse(xhr.responseText);
    setMessage(`Subido ${r.name} (${r.size_mb} MB)`);
    refreshClips(r.name);
  };
  xhr.onerror = () => { setBar('clipupload', null); setMessage('Error al subir el vídeo'); };
  setBar('clipupload', 0);
  xhr.send(fd);
};

$('clipdel').onclick = async () => {
  const name = $('cliplist').value;
  if (!name || !confirm(`¿Borrar ${name} de la carpeta clips/?`)) return;
  await api('/api/clips/delete', { name });
  refreshClips();
};

const CLIP_QUALITY = {
  max: { model: 'full+heavy', tta_flip: true },
  balanced: { model: 'full', tta_flip: true },
  fast: { model: 'full', tta_flip: false },
};
$('clip_min_cutoff').oninput = () => { $('v_clip_min_cutoff').textContent = $('clip_min_cutoff').value; };

$('clipgo').onclick = async () => {
  const name = $('cliplist').value;
  if (!name) { setMessage('Sube o elige un clip primero'); return; }
  const options = {
    ...CLIP_QUALITY[$('clip_quality').value],
    rotate: $('clip_rotate').value, calibration: $('clip_calibration').value,
    hands: $('clip_hands').checked, face: $('clip_face').checked,
    foot_lock: $('clip_foot_lock').checked, mirror: $('clip_mirror').checked,
    min_cutoff: +$('clip_min_cutoff').value,
    start_s: +$('clip_start').value || 0, end_s: +$('clip_end').value || 0,
  };
  const r = await api('/api/clip/process', { name, options });
  if (!r.ok) setMessage(r.error);
  clipPhase = null;
};
$('clipcancel').onclick = () => api('/api/clip/cancel', {});

const CLIP_PHASES = { open: 'Abriendo vídeo', orient: 'Detectando orientación', detect: 'Analizando',
  refine: 'Refinando trayectorias', export: 'Exportando', done: 'Listo', cancelled: 'Cancelado', error: 'Error' };
let clipPhase = null;
function showClip(c) {
  if (!c) return;
  const busy = !['done', 'cancelled', 'error'].includes(c.phase);
  $('clipgo').disabled = busy;
  let frac = null;
  if (busy) frac = c.phase === 'detect' && c.total ? c.done / c.total : (c.phase === 'detect' ? 0 : 1);
  setBar('clipprog', frac);
  let txt = `${CLIP_PHASES[c.phase] || c.phase} · ${c.file}`;
  if (c.phase === 'detect' && c.total) {
    txt += ` · ${c.done}/${c.total} · ${c.fps} fps`;
    if (c.eta !== null && c.eta !== undefined) txt += ` · quedan ~${Math.ceil(c.eta)} s`;
  }
  if (c.phase === 'done' && c.result) {
    const r = c.result;
    txt = `Listo: ${r.frames} fotogramas (${(r.detected * 100).toFixed(0)}% con persona), ` +
      `${r.fps} fps, calibración ${r.calibration}, ${r.seconds} s de proceso.`;
    if (r.warnings.length) txt += ' ⚠ ' + r.warnings.join(' · ');
  }
  if (c.phase === 'error') txt += `: ${c.error}`;
  $('clipinfo').textContent = txt;
  if (c.phase !== clipPhase) {
    if (['done', 'cancelled', 'error'].includes(c.phase) && clipPhase !== null) refreshRecordings();
    clipPhase = c.phase;
  }
}

const liveCfg = {
  seg_input: (v) => ({ segmentation: { enabled: v !== 'off', apply_to_input: v !== 'off', protect_body: v === 'smart' } }),
  mirror: (v) => ({ pose: { mirror: v } }),
  floor_lock: (v) => ({ retarget: { floor_lock: v } }),
  foot_lock: (v) => ({ retarget: { foot_lock: v } }),
  root_motion: (v) => ({ retarget: { root_motion: v } }),
  min_cutoff: (v) => ({ enhancer: { min_cutoff: +v } }),
  beta: (v) => ({ enhancer: { beta: +v } }),
  depth_lock: (v) => ({ enhancer: { depth_lock: +v } }),
  predict_ms: (v) => ({ enhancer: { predict_ms: +v } }),
};
for (const [id, fn] of Object.entries(liveCfg)) {
  const el = $(id);
  const read = () => el.type === 'checkbox' ? el.checked : el.value;
  const show = () => { const s = $('v_' + id); if (s) s.textContent = el.value; };
  el.addEventListener(el.type === 'range' ? 'input' : 'change', () => { show(); api('/api/config', fn(read())); });
  show();
}

async function loadConfig() {
  const c = await api('/api/config');
  $('source').value = c.capture.source;
  $('facing').value = c.capture.camera_facing;
  $('rotate').value = String(c.capture.rotate);
  $('auto_rotate').checked = c.capture.auto_rotate;
  $('maxsize').value = String(c.capture.max_size);
  $('webcam').value = c.capture.webcam_index;
  $('filepath').value = c.capture.file_path;
  const sg = c.segmentation;
  $('seg_input').value = !sg.enabled || !sg.apply_to_input ? 'off' : (sg.protect_body ? 'smart' : 'strict');
  $('mirror').checked = c.pose.mirror;
  $('floor_lock').checked = c.retarget.floor_lock;
  $('foot_lock').checked = c.retarget.foot_lock;
  $('root_motion').value = c.retarget.root_motion;
  for (const k of ['min_cutoff', 'beta', 'depth_lock', 'predict_ms']) {
    $(k).value = c.enhancer[k];
    $('v_' + k).textContent = c.enhancer[k];
  }
  const cc = c.clip;
  $('clip_quality').value = cc.model.includes('+') ? 'max' : (cc.tta_flip ? 'balanced' : 'fast');
  $('clip_rotate').value = cc.rotate;
  $('clip_calibration').value = cc.calibration;
  $('clip_hands').checked = cc.hands;
  $('clip_face').checked = cc.face;
  $('clip_foot_lock').checked = cc.foot_lock;
  $('clip_mirror').checked = cc.mirror;
  $('clip_min_cutoff').value = cc.min_cutoff;
  $('v_clip_min_cutoff').textContent = cc.min_cutoff;
  syncSourceFields();
}

document.querySelectorAll('.tabs button').forEach(b => {
  b.onclick = () => {
    document.querySelectorAll('.tabs button').forEach(x => x.classList.toggle('active', x === b));
    api('/api/preview_mode', { mode: b.dataset.mode });
  };
});

const STAGE_NAMES = { segmentation: 'Segmentación', pose_enhancer: 'Pose + enhancer', retarget_send: 'Retarget + envío',
  frame_to_send: 'Frame → envío (total)', preview: 'Vista previa (MJPEG)' };
async function pollStatus() {
  try {
    const s = await api('/api/status');
    const st = $('state');
    st.textContent = s.state; st.className = 'pill ' + s.state;
    if (s.message) setMessage(s.message);
    if (s.rotate !== undefined && document.activeElement !== $('rotate')) $('rotate').value = String(s.rotate);
    $('fps').textContent = s.fps.toFixed(0);
    $('quality').textContent = s.tracking ? `${s.quality.toFixed(0)}%` : 'sin persona';
    const lat = s.stages_ms.frame_to_send;
    $('latency').textContent = lat ? `${lat.toFixed(0)} ms` : '–';
    $('stages').innerHTML = Object.entries(s.stages_ms).map(([k, v]) =>
      `<tr><td>${STAGE_NAMES[k] ?? k}</td><td>${v.toFixed(1)}</td></tr>`).join('');
    const c = s.capture || {};
    $('capinfo').innerHTML = c.state ? `${c.state} · ${c.message || ''}<br>${c.width}×${c.height} @ ${c.fps} fps · ${c.serial || ''}` : '–';
    const miss = s.missing_parts && s.missing_parts.length ? ` · ⚠ No se ve: ${s.missing_parts.join(', ')}` :
      (s.tracking ? ' · ✔ cuerpo completo en cuadro' : '');
    $('calinfo').textContent = (s.calibrated ? `Calibrado · altura ≈ ${s.calibration.height} m` : 'Sin calibrar') + miss;
    recording = s.recording;
    $('rec').classList.toggle('on', recording);
    $('rec').textContent = recording ? '■ Parar' : '● Grabar';
    $('recinfo').textContent = recording ? `${s.rec_frames} frames` : (s.replaying ? 'reproduciendo…' : '');
    showClip(s.clip);
  } catch (e) {}
  setTimeout(pollStatus, 500);
}

loadConfig().then(refreshDevices);
refreshRecordings();
refreshClips();
pollStatus();
refreshCharacters();
