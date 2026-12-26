import * as T from "three";
import { TransformControls } from "three/addons/controls/TransformControls.js";
const $ = (id) => document.getElementById(id);
const axes = ["x", "y", "z"];
const deg = T.MathUtils.radToDeg,
  rad = T.MathUtils.degToRad;

export function editing(scene, camera, orbit, canvas, draw) {
  let editable = true;
  const pivot = new T.Group(),
    tool = new TransformControls(camera, canvas);
  const outline = new T.Box3Helper(new T.Box3(), 0x94f5ca);
  outline.material.depthTest = false;
  outline.renderOrder = 100;
  outline.visible = false;
  scene.add(pivot, tool.getHelper(), outline);
  const objects = new Map(),
    reverse = new WeakMap(),
    changed = new Map();
  let root,
    selected = [],
    before = [],
    future = [],
    origin,
    originals,
    dragged = false,
    down,
    hidden = new Set();
  const record = (o) => ({
    id: reverse.get(o),
    parent: reverse.get(o.parent) || null,
    name: o.name,
    p: o.position.toArray(),
    r: o.quaternion.toArray(),
    s: o.scale.toArray(),
    visible: o.visible,
    copy: o.userData.workspaceCopy,
    material: o.material?.color
      ? {
          color: o.material.color.getHex(),
          roughness: o.material.roughness,
          metalness: o.material.metalness,
        }
      : null,
  });
  const cache = (o) => changed.set(reverse.get(o), record(o));
  function initialize(model) {
    root = model;
    objects.clear();
    selected = [];
    before = [];
    future = [];
    changed.clear();
    hidden.clear();
    model.traverse((o) => {
      if (o === model) return;
      const id = "n" + objects.size;
      objects.set(id, o);
      reverse.set(o, id);
      o.name ||= (o.isMesh ? "Mesh " : "Group ") + objects.size;
      if (o.material?.color) o.material = o.material.clone();
    });
    select(null);
  }
  function saveStep(list) {
    if (!list.length) return;
    before.push(list.map((o) => ({ old: record(o), node: o })));
    if (before.length > 60) before.shift();
    future = [];
  }
  function apply(o, row) {
    const parent = objects.get(row.parent) || root;
    if (parent !== o.parent) parent.add(o);
    o.name = row.name;
    o.position.fromArray(row.p);
    o.scale.fromArray(row.s);
    o.quaternion.fromArray(row.r);
    o.visible = row.visible;
    if (row.material && o.material?.color) {
      const m = o.material;
      m.color.setHex(row.material.color);
      if (m.isMeshStandardMaterial) {
        m.roughness = row.material.roughness;
        m.metalness = row.material.metalness;
      }
    }
    o.updateMatrixWorld(true);
    cache(o);
  }
  function step(from, to) {
    const list = from.pop();
    if (!list) return;
    to.push(list.map(({ node }) => ({ node, old: record(node) })));
    for (const { old, node } of list) apply(node, old);
    selected = list.map((i) => i.node).filter((o) => o.visible);
    refresh();
  }
  $("undo").onclick = () => step(before, future);
  $("redo").onclick = () => step(future, before);
  function copyObject(source, id) {
    const o = source.clone(false);
    o.userData.workspaceCopy =
      source.userData.workspaceCopy || reverse.get(source);
    if (o.material?.color) o.material = o.material.clone();
    o.visible = false;
    o.name += " copy";
    objects.set(id, o);
    reverse.set(o, id);
    source.parent.add(o);
    return o;
  }
  function restore(rows) {
    for (const row of rows) {
      if (row.copy && !objects.has(row.id))
        copyObject(objects.get(row.copy), row.id);
    }
    for (const row of rows) {
      const node = objects.get(row.id);
      if (!node) throw Error("Saved node missing from this source revision");
      let parent = objects.get(row.parent);
      while (parent) {
        if (parent === node) throw Error("Circular hierarchy");
        parent = parent.parent;
      }
      apply(node, row);
    }
    refresh();
  }
  function duplicate() {
    if (!selected.length) return;
    const copies = [],
      tops = [];
    const recurse = (source, parent) => {
      const clone = copyObject(source, crypto.randomUUID());
      if (parent) parent.add(clone);
      copies.push(clone);
      for (const child of [...source.children]) recurse(child, clone);
      return clone;
    };
    for (const o of selected) tops.push(recurse(o));
    saveStep(copies);
    for (const o of copies) {
      o.visible = true;
      cache(o);
    }
    for (const o of tops) {
      o.position.x += Math.max(
        0.1,
        bounds([o]).getSize(new T.Vector3()).length() * 0.12,
      );
      cache(o);
    }
    selected = tops;
    refresh();
  }
  function visible(value) {
    const list = value
      ? [...objects.values()].filter((o) => !o.visible)
      : selected;
    saveStep(list);
    for (const o of list) {
      o.visible = value;
      cache(o);
    }
    if (!value) selected = [];
    refresh();
  }
  $("copy").onclick = $("duplicate").onclick = duplicate;
  $("hideObject").onclick = () => visible(false);
  $("restore").onclick = () => visible(true);
  function bounds(list = selected) {
    const box = new T.Box3();
    for (const o of list) {
      o.updateWorldMatrix(true, true);
      box.expandByObject(o);
    }
    return box;
  }
  function align() {
    tool.detach();
    outline.visible = false;
    if (!selected.length) return;
    const box = bounds();
    if (box.isEmpty()) return;
    outline.box.copy(box);
    outline.visible = true;
    box.getCenter(pivot.position);
    pivot.scale.setScalar(1);
    pivot.quaternion.identity();
    if (tool.space === "local")
      selected[0].getWorldQuaternion(pivot.quaternion);
    pivot.updateMatrixWorld(true);
    tool.attach(pivot);
  }
  function select(o, extend = false) {
    if (!editable && o) return;
    if (!o) selected = [];
    else if (!extend) selected = [o];
    else if (selected.includes(o)) selected = selected.filter((i) => i !== o);
    else {
      selected = selected.filter(
        (i) => !i.getObjectById(o.id) && !o.getObjectById(i.id),
      );
      selected.push(o);
    }
    refresh();
  }
  function hierarchy() {
    const nodes = $("nodes"),
      filter = $("search").value.toLowerCase(),
      fragment = document.createDocumentFragment();
    let count = 0;
    function item(o, level) {
      const id = reverse.get(o);
      if (
        (!filter || o.name.toLowerCase().includes(filter)) &&
        (count < 500 || selected.includes(o))
      ) {
        count++;
        const b = document.createElement("button"),
          arrow = document.createElement("span");
        arrow.textContent = o.children.length
          ? hidden.has(o)
            ? "▸"
            : "▾"
          : o.visible
            ? "◇"
            : "–";
        b.append(arrow, document.createTextNode(o.name));
        b.title = o.name;
        b.classList.toggle("active", selected.includes(o));
        b.style.paddingLeft = 6 + level * 11 + "px";
        b.onclick = (e) => {
          if (e.target === arrow && o.children.length) {
            if (hidden.has(o)) hidden.delete(o);
            else hidden.add(o);
            hierarchy();
          } else select(o, e.shiftKey || e.metaKey || e.ctrlKey);
        };
        b.draggable = true;
        b.ondragstart = (e) => e.dataTransfer.setData("text/flint-node", id);
        b.ondragover = (e) => e.preventDefault();
        b.ondrop = (e) => {
          e.stopPropagation();
          moveUnder(e, o);
        };
        fragment.append(b);
      }
      if (!hidden.has(o) || filter)
        for (const child of o.children) item(child, level + 1);
    }
    function moveUnder(e, target) {
      e.preventDefault();
      const o = objects.get(e.dataTransfer.getData("text/flint-node"));
      if (!o || o.getObjectById(target.id) || o.parent === target) return;
      saveStep([o]);
      target.attach(o);
      cache(o);
      select(o);
    }
    nodes.ondragover = (e) => e.preventDefault();
    nodes.ondrop = (e) => moveUnder(e, root);
    if (root) for (const o of root.children) item(o, 0);
    if (count >= 500) fragment.append("Filter to see more nodes");
    nodes.replaceChildren(fragment);
  }
  $("search").oninput = hierarchy;
  function properties() {
    const el = $("properties");
    el.replaceChildren();
    if (!selected.length) {
      el.textContent = objects.size + " scene nodes";
      return;
    }
    const o = selected[0];
    const title = document.createElement("input");
    title.style.width = "100%";
    title.value = selected.length > 1 ? selected.length + " selected" : o.name;
    title.disabled = selected.length > 1;
    title.onchange = () => {
      saveStep([o]);
      o.name = title.value.trim() || o.name;
      cache(o);
      refresh();
    };
    el.append(title);
    for (const [key, text] of [
      ["position", "Position"],
      ["rotation", "Rotation °"],
      ["scale", "Scale"],
    ]) {
      const row = document.createElement("div");
      row.className = "triple";
      const caption = document.createElement("label");
      caption.textContent = text + " · local";
      for (const axis of axes) {
        const input = document.createElement("input");
        input.type = "number";
        input.step = key === "rotation" ? 1 : 0.01;
        input.value = +(
          key === "rotation" ? deg(o[key][axis]) : o[key][axis]
        ).toFixed(4);
        input.setAttribute("aria-label", text + " " + axis);
        input.onchange = () => {
          const n = input.valueAsNumber;
          if (
            !Number.isFinite(n) ||
            Math.abs(n) > 1e7 ||
            (key === "scale" && Math.abs(n) < 0.00001)
          )
            return properties();
          saveStep(selected);
          const delta = (key === "rotation" ? rad(n) : n) - o[key][axis];
          for (const obj of selected) {
            obj[key][axis] += delta;
            cache(obj);
          }
          refresh();
        };
        row.append(input);
      }
      el.append(caption, row);
    }
    if (o.material?.color) {
      for (const key of ["color", "roughness", "metalness"]) {
        if (o.material[key] === undefined) continue;
        const label = document.createElement("label");
        label.textContent =
          key === "color"
            ? "Base color"
            : key === "roughness"
              ? "Roughness"
              : "Metalness";
        const input = document.createElement("input");
        input.type = key === "color" ? "color" : "range";
        input.min = 0;
        input.max = 1;
        input.step = 0.01;
        input.value =
          key === "color"
            ? "#" + o.material.color.getHexString()
            : o.material[key];
        let pending = false;
        input.oninput = () => {
          if (!pending) {
            saveStep([o]);
            pending = true;
          }
          if (key === "color") o.material.color.set(input.value);
          else o.material[key] = +input.value;
          cache(o);
          draw();
        };
        input.onchange = () => {
          pending = false;
        };
        label.append(input);
        el.append(label);
      }
    }
    const show = document.createElement("button");
    show.textContent = o.visible ? "Hide selection" : "Show selection";
    show.onclick = () => {
      if (o.visible) visible(false);
      else {
        saveStep([o]);
        o.visible = true;
        cache(o);
        refresh();
      }
    };
    el.append(show);
  }
  function refresh() {
    align();
    properties();
    hierarchy();
    draw();
  }
  function mode(m) {
    tool.setMode(m);
    document
      .querySelectorAll("[data-mode]")
      .forEach((b) => b.classList.toggle("active", b.dataset.mode === m));
    draw();
  }
  document
    .querySelectorAll("[data-mode]")
    .forEach((b) => (b.onclick = () => mode(b.dataset.mode)));
  mode("translate");
  $("coords").onchange = () => {
    tool.setSpace($("coords").value.toLowerCase());
    align();
    draw();
  };
  $("snap").onclick = () => {
    const on = $("snap").classList.toggle("active");
    tool.setTranslationSnap(on ? 0.25 : null);
    tool.setRotationSnap(on ? rad(15) : null);
    tool.setScaleSnap(on ? 0.1 : null);
  };
  tool.addEventListener("mouseDown", () => {
    dragged = true;
    orbit.enabled = false;
    saveStep(selected);
    origin = pivot.matrixWorld.clone().invert();
    originals = selected.map((o) => o.matrixWorld.clone());
  });
  tool.addEventListener("objectChange", () => {
    if (!origin) return;
    pivot.updateMatrixWorld(true);
    const delta = pivot.matrixWorld.clone().multiply(origin);
    selected.forEach((o, i) => {
      const local = o.parent.matrixWorld
        .clone()
        .invert()
        .multiply(delta)
        .multiply(originals[i]);
      local.decompose(o.position, o.quaternion, o.scale);
      cache(o);
    });
    outline.box.copy(bounds());
    draw();
  });
  tool.addEventListener("change", draw);
  tool.addEventListener("mouseUp", () => {
    orbit.enabled = true;
    origin = null;
    properties();
    draw();
  });
  function release() {
    if (!tool.dragging) return;
    tool.pointerUp(null);
    orbit.enabled = true;
    origin = null;
    properties();
    draw();
  }
  canvas.addEventListener("pointercancel", release);
  window.addEventListener("blur", release);
  const ray = new T.Raycaster();
  canvas.addEventListener(
    "pointerdown",
    (e) => {
      dragged = false;
      down = [e.clientX, e.clientY];
      canvas.focus();
    },
    true,
  );
  canvas.addEventListener("pointerup", (e) => {
    if (
      !editable ||
      !root ||
      !down ||
      dragged ||
      $("fly").ariaPressed === "true" ||
      Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4
    )
      return;
    const b = canvas.getBoundingClientRect();
    ray.setFromCamera(
      {
        x: ((e.clientX - b.left) * 2) / b.width - 1,
        y: 1 - ((e.clientY - b.top) * 2) / b.height,
      },
      camera,
    );
    const hit = ray.intersectObject(root, true).find(({ object }) => {
      for (let n = object; n; n = n.parent) if (!n.visible) return false;
      return true;
    });
    if (e.button === 0)
      select(hit?.object, e.shiftKey || e.metaKey || e.ctrlKey);
    if (e.button === 2) {
      if (hit && !selected.includes(hit.object)) select(hit.object);
      const menu = $("menu");
      menu.style.left = Math.min(innerWidth - 173, e.clientX) + "px";
      menu.style.top = Math.min(innerHeight - 165, e.clientY) + "px";
      menu.show();
    }
  });
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  document.addEventListener("pointerdown", (e) => {
    if (!e.target.closest("dialog")) $("menu").close();
  });
  $("menu").onclick = () => $("menu").close();
  return {
    editing(value) {
      editable = value;
      tool.enabled = value;
      if (!value) {
        select(null);
        $("menu").close();
      }
    },
    initialize,
    mode,
    restore,
    bounds,
    rows: () => [...changed.values()],
    select,
    tool,
    outline,
    camera: (c) => {
      camera = c;
      tool.camera = c;
      align();
    },
    get selection() {
      return selected;
    },
  };
}
