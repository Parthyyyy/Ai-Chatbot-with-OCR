import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

/** A 3D head whose mouth follows the loudness of the speech. */
export class Avatar {
  constructor(holder) {
    this.holder = holder;
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(35, 1, 0.1, 50);
    this.camera.position.z = 1.5;
    this.renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    holder.append(this.renderer.domElement);
    const light = new THREE.DirectionalLight(0xffffff, 2);
    light.position.set(0, 1, 1);
    this.scene.add(new THREE.AmbientLight(0xffffff, 1.5), light);
    this.people = {};
    this.audio = new Audio();
    this.level = 0;
    new ResizeObserver(() => this.resize()).observe(holder);
    this.renderer.setAnimationLoop(() => this.draw());
  }

  resize() {
    const { clientWidth: w, clientHeight: h } = this.holder;
    if (!w || !h) return;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  async choose(name) {
    this.wanted = name;
    this.people[name] ??= new GLTFLoader().loadAsync(`/static/${name}.glb`).then(({ scene }) => {
      scene.scale.setScalar(1.5);
      scene.position.y = name === "female" ? -2.32 : -2.45;
      scene.visible = false;
      scene.traverse((part) => { if (part.morphTargetDictionary && "mouthOpen" in part.morphTargetDictionary) (scene.userData.mouths ??= []).push(part); });
      this.scene.add(scene);
      return scene;
    });
    const person = await this.people[name];
    if (this.wanted !== name) return; // another one was chosen while this loaded
    for (const other of Object.values(this.people)) (await other).visible = false;
    person.visible = true;
    this.person = person;
  }

  /** Browsers only allow sound after a click or key press, so this is called from one. */
  async speak(url) {
    if (!this.context) {
      this.context = new AudioContext();
      this.analyser = this.context.createAnalyser();
      this.analyser.fftSize = 256;
      this.context.createMediaElementSource(this.audio).connect(this.analyser).connect(this.context.destination);
      this.bins = new Uint8Array(this.analyser.frequencyBinCount);
    }
    await this.context.resume();
    this.audio.src = url;
    await this.audio.play();
  }

  stop() { this.audio.pause(); }

  draw() {
    let loudness = 0;
    if (this.analyser && !this.audio.paused) {
      this.analyser.getByteFrequencyData(this.bins);
      loudness = Math.min(1, this.bins.reduce((sum, v) => sum + v, 0) / this.bins.length / 60);
    }
    this.level += ((loudness < 0.05 ? 0 : loudness) - this.level) * 0.4;
    for (const mouth of this.person?.userData.mouths ?? []) mouth.morphTargetInfluences[mouth.morphTargetDictionary.mouthOpen] = this.level;
    this.renderer.render(this.scene, this.camera);
  }
}
