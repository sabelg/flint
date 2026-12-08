// Named membership comes from the captured Stage3D hierarchy, including batch members.
function createFlintScene(frames) {
  const groups = new Map();
  const byName = new Map();
  const generated = new Map();
  let panel;
  let revision = 0;
  function ensureGroup(name) {
    if(groups.has(name))return;
    let visible=true,opacity=1;
    const listeners=new Set();
    function changed(){revision++;listeners.forEach(sync=>sync())}
    groups.set(name,{
      get visible(){return visible},
      set visible(value){if(visible!==Boolean(value)){visible=Boolean(value);changed()}},
      get opacity(){return opacity},
      set opacity(value){
        if(!Number.isFinite(value))return;
        value=Math.min(1,Math.max(0,value));
        if(opacity!==value){opacity=value;changed()}
      },listeners,
    });
  }
  for(const frame of frames)for(const draw of frame.draws)for(const name of draw.names||[])ensureGroup(name);
  // WebAssembly uses dense render handles. Lookup by authored creation order
  // also works when the renderer reorders draws or expands an instance batch.
  const ordered = frames[0].draws.map((draw, index) => ({draw, index}));
  ordered.sort((a,b) => a.draw.owner - b.draw.owner || a.index - b.index);
  for (const {draw, index} of ordered) {
    for (const name of draw.names || []) {
      if (!byName.has(name)) byName.set(name, []);
      byName.get(name).push(index);
    }
  }
  function group(name) {
    const result = groups.get(name);
    if (!result) throw Error("No exported mesh or group named " + name);
    return result;
  }
  return {
    group,
    registerModel(name, handles) {
      if(groups.has(name))throw Error("A scene group already uses "+name);
      ensureGroup(name);byName.set(name,handles.slice());revision++;
      return ()=>{groups.delete(name);byName.delete(name);revision++};
    },
    get revision() { return revision; },
    find(name, index = 0) { return byName.get(name)?.[index] ?? -1; },
    resolve(draw) {
      let alpha = 1;
      for (const name of draw.names || []) {
        const g = groups.get(name);
        // Imported GLB meshes can become drawable while their textures are still
        // loading and before registerModel commits the group. Use the default
        // visible state during that short interval.
        if (!g) continue;
        if (!g.visible || g.opacity === 0) return null;
        alpha *= g.opacity;
      }
      if (alpha === 1) return draw;
      const surface = draw.surface.slice();
      surface[2] *= alpha;
      surface[3] *= alpha;  // Preserve the authored cutout silhouette during the fade.
      return {...draw, surface, blend: 1};
    },
    addControl(name, label, fade) {
      if (!groups.has(name)) return false;
      const key = (fade ? "opacity/" : "visible/") + name;
      if (generated.has(key)) return true;
      if (!panel) {
        panel = document.createElement("fieldset");
        panel.className = "flint-group-controls";
        const title = document.createElement("legend");
        title.textContent = "Scene controls";
        panel.append(title);
        document.body.append(panel);
      }
      const row = document.createElement("label");
      const input = document.createElement("input");
      const g = group(name);
      if (fade) {
        input.type = "range";
        input.min = "0"; input.max = "1"; input.step = ".01";
        input.value = g.opacity;
        input.dataset.flintOpacity = name;
      } else {
        input.type = "checkbox";
        input.checked = g.visible;
        input.dataset.flintVisible = name;
      }
      row.append(document.createTextNode(label || name), input);
      panel.append(row);
      generated.set(key, input);
      this.bind(row);
      return true;
    },
    bind(root, control) {
      for (const el of root.querySelectorAll("[data-flint-visible],[data-flint-opacity]")) {
        const fade = el.hasAttribute("data-flint-opacity");
        const g = group(fade ? el.dataset.flintOpacity : el.dataset.flintVisible);
        const button = el.tagName === "BUTTON";
        if (fade && el.type !== "range" || !fade && !button && el.type !== "checkbox")
          throw Error("Bind visibility to a button or checkbox and opacity to a range.");
        if (fade) {
          if (!el.hasAttribute("max")) el.max = "1";
          if (!el.hasAttribute("step")) el.step = "any";
          g.opacity = el.valueAsNumber;
        } else g.visible = button ? el.getAttribute("aria-pressed") !== "false" : el.checked;
        const sync = () => {
          if (fade) el.value = g.opacity;
          else if (button) el.setAttribute("aria-pressed", String(g.visible));
          else el.checked = g.visible;
        };
        g.listeners.add(sync);
        sync();
        el.addEventListener(button ? "click" : "input", () => {
          if (fade) g.opacity = el.valueAsNumber;
          else g.visible = button ? !g.visible : el.checked;
        });
      }
      for (const el of root.querySelectorAll("[data-flint-control]")) {
        const key = Number(el.dataset.flintControl);
        if (!control || !Number.isInteger(key) || !["range","checkbox"].includes(el.type))
          throw Error("A callback control requires a numeric key, a checkbox or range, and flint_control.");
        const send = () => control(key, el.type === "checkbox" ? Number(el.checked) : el.valueAsNumber);
        send();
        el.addEventListener("input", send);
      }
    },
  };
}
