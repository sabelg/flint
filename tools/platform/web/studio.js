const el = (id) => document.getElementById(id);
let manualShots = [];
let requestedJob = new URLSearchParams(location.search).get("job");
for (let deg = 0; deg < 360; deg += 30)
  el("sector").add(new Option(deg + "°", deg));
function showCoverage() {
  const ring = el("ring").value,
    taken = new Set(
      manualShots.filter((s) => s.ring === ring).map((s) => s.degrees),
    );
  const missing = Array.from({ length: 12 }, (_, i) => i * 30).filter(
    (d) => !taken.has(d),
  );
  el("coverage").textContent =
    manualShots.length +
    " tomas · " +
    ring +
    " · sectores pendientes: " +
    (missing.join("°, ") || "ninguno");
  if (missing.length) el("sector").value = missing[0];
}
el("ring").onchange = showCoverage;
el("phone").onchange = (e) => {
  const file = e.target.files[0];
  if (file) {
    manualShots.push({
      file,
      ring: el("ring").value,
      degrees: +el("sector").value,
    });
    showCoverage();
  }
  e.target.value = "";
};
let project,
  tab = "resultados",
  jobSignature = "";
async function api(path, body, raw) {
  const response = await fetch(path, {
    method: body === undefined && !raw ? "GET" : "POST",
    headers: raw ? {} : { "Content-Type": "application/json" },
    body: raw || JSON.stringify(body),
  });
  const data = await response.json();
  if (!response.ok)
    throw Error(
      typeof data.detail === "string"
        ? data.detail
        : JSON.stringify(data.detail),
    );
  return data;
}
function status(s) {
  el("status").textContent = s;
}
const base = () => "/v1/projects/" + project;
function setTab(name) {
  tab = name;
  for (const id of ["capturar", "personalizar", "resultados", "laboratorio"])
    el(id).hidden = id !== tab;
  for (const b of document.querySelectorAll("[data-tab]"))
    b.classList.toggle("sel", b.dataset.tab === tab);
  if (name === "laboratorio") loadComparison().catch((e) => status(e.message));
  if (name === "resultados") refresh().catch((e) => status(e.message));
}
for (const b of document.querySelectorAll("[data-tab]"))
  b.onclick = () => setTab(b.dataset.tab);
function form(id, fn) {
  el(id).onsubmit = async (e) => {
    e.preventDefault();
    const b = e.submitter;
    b.disabled = true;
    try {
      await fn();
    } catch (ex) {
      status(ex.message);
    } finally {
      b.disabled = false;
    }
  };
}
function make(tag, text) {
  const n = document.createElement(tag);
  n.textContent = text;
  return n;
}
async function loadProjects(preferred) {
  const list = await api("/v1/projects");
  el("login").hidden = true;
  el("studio").hidden = false;
  el("projects").replaceChildren();
  function select(p) {
    manualShots = [];
    el("files").value = "";
    el("logo").value = "";
    showCoverage();
    project = p.id;
    el("title").textContent = p.name;
    el("active").hidden = false;
    el("preview").replaceChildren();
    el("jobs").replaceChildren();
    for (const b of el("projects").children)
      b.classList.toggle("sel", b.dataset.id === p.id);
    jobSignature = "";
    setTab("resultados");
  }
  for (const p of list) {
    const b = make("button", p.name);
    b.dataset.id = p.id;
    b.onclick = () => select(p);
    el("projects").append(b);
  }
  const chosen =
    list.find(
      (p) =>
        p.id ===
        (preferred || new URLSearchParams(location.search).get("project")),
    ) || list[0];
  if (chosen) select(chosen);
}
form("loginform", async () => {
  await api("/v1/session", { code: el("code").value.trim() });
  el("code").value = "";
  status("");
  await loadProjects();
});
form("newproject", async () => {
  const p = await api("/v1/projects", { name: el("pname").value });
  el("pname").value = "";
  await loadProjects(p.id);
  setTab("capturar");
});
el("op").onchange = () => (el("geo").hidden = el("op").value !== "terrains");
async function upload(path, file) {
  return (
    await api(
      path + "/assets?name=" + encodeURIComponent(file.name),
      undefined,
      file,
    )
  ).id;
}
form("captureform", async () => {
  const path = base(),
    assets = [],
    guide = [],
    shots = [...manualShots],
    files = [...el("files").files, ...shots.map((s) => s.file)];
  if (!files.length)
    throw Error("Añade una fotografía o un archivo antes de procesar.");
  for (const f of files) {
    status("Subiendo " + (assets.length + 1) + " / " + files.length);
    assets.push(await upload(path, f));
  }
  for (const [i, s] of shots.entries())
    guide.push({
      asset: assets[files.length - shots.length + i],
      ring: s.ring,
      approximate_degrees: s.degrees,
    });
  const cap = await api(path + "/captures", {
    metadata: { manual_sectors: guide },
    kind: el("kind").value,
    source: el("source").value,
    license: el("license").value,
    assets,
  });
  const op = el("op").value,
    body = { capture: cap.id };
  if (op === "reconstructions") body.profile = el("profile").value;
  if (op === "terrains")
    Object.assign(body, {
      surface: el("surface").value,
      vertical_reference: el("datum").value,
      vertical_unit: "metre",
      vertical_rmse_m: +el("rmse").value,
      interval_m: +el("interval").value,
    });
  await api(path + "/" + op, body);
  status("Trabajo enviado");
  setTab("resultados");
});
form("customform", async () => {
  const path = base(),
    logo = el("logo").files[0];
  await api(path + "/customizations", {
    diameter_mm: +el("diameter").value,
    height_mm: +el("height").value,
    text: el("design").value,
    design_width_mm: +el("dw").value,
    design_height_mm: +el("dh").value,
    angle_deg: +el("angle").value,
    material: el("material").value,
    rotation_deg: +el("rotation").value,
    font: el("font").value,
    logo: logo ? await upload(path, logo) : null,
  });
  status("Diseño enviado");
  setTab("resultados");
});
const names = {
  depth: "Nube RGB-D calibrada",
  customization: "Diseño cilíndrico",
  analysis: "Análisis de captura",
  reconstruction: "Fotogrametría",
  terrain: "Modelo de elevación",
  model: "Modelo importado",
  gaussian: "Gaussian Splatting",
  aerial: "Ortomosaico y superficie",
  articulation: "Articulación de control",
};
async function loadComparison() {
  const path = base();
  const jobs = (await api(path + "/jobs")).filter((job) => job.result);
  if (path !== base() || tab !== "laboratorio") return;
  for (const [index, id] of ["labA", "labB"].entries()) {
    const field = el(id);
    field.replaceChildren(
      ...jobs.map(
        (j) =>
          new Option(
            (names[j.spec.operation] || j.spec.operation) +
              " · " +
              (j.spec.profile || j.spec.quality || j.id.slice(0, 8)) +
              " · " +
              new Date(j.created * 1000).toLocaleString(),
            j.id,
          ),
      ),
    );
    field.selectedIndex = Math.min(index, jobs.length - 1);
    field.onchange = compare;
  }
  function compare() {
    const selected = [el("labA"), el("labB")].map((f) =>
      jobs.find((j) => j.id === f.value),
    );
    const target = el("comparison");
    target.replaceChildren();
    if (!selected.every(Boolean)) {
      target.textContent = "Procesa una captura para ver sus mediciones.";
      return;
    }
    const table = document.createElement("table");
    const head = table.createTHead().insertRow();
    for (const label of ["Medición", "Primera versión", "Segunda versión"])
      head.append(make("th", label));
    const body = table.createTBody();
    const data = selected.map((j) => ({
      estado: j.state,
      trabajo: j.id,
      origen: j.spec.capture || j.spec.reconstruction || "—",
      ...j.result.metrics,
    }));
    for (const key of new Set(data.flatMap(Object.keys))) {
      const row = body.insertRow();
      row.append(make("th", key));
      for (const item of data) {
        const v = item[key];
        row.insertCell().textContent =
          v == null
            ? "—"
            : typeof v === "object"
              ? JSON.stringify(v)
              : String(v);
      }
    }
    target.append(table);
  }
  compare();
}
async function refresh() {
  if (!project || tab !== "resultados") return;
  const path = base(),
    list = await api(path + "/jobs");
  if (path !== base()) return;
  const sig = JSON.stringify(list.map((j) => [j.id, j.state, j.stage]));
  if (sig === jobSignature) return;
  jobSignature = sig;
  el("jobs").replaceChildren();
  if (!list.length)
    el("jobs").append(make("p", "Todavía no hay trabajos en este proyecto."));
  for (const j of list) {
    const card = make("div", "");
    card.className = "job";
    card.append(
      make("strong", names[j.spec.operation] || j.spec.operation),
      make(
        "small",
        new Date(j.created * 1000).toLocaleString() +
          " · " +
          (j.error || j.stage),
      ),
    );
    if (j.result) {
      const files = j.result.files;
      if (Object.keys(files).some((n) => /\.(glb|splat)$/.test(n))) {
        const b = make("button", "Explorar en 3D");
        b.onclick = async () => {
          try {
            const t = await api(path + "/jobs/" + j.id + "/viewer-ticket", {});
            if (path !== base()) return;
            history.replaceState(
              null,
              "",
              "?" + new URLSearchParams({ project, job: j.id }),
            );
            const frame = document.createElement("iframe");
            frame.src = t.viewer;
            frame.title = "Visor 3D";
            el("preview").replaceChildren(frame);
            frame.scrollIntoView({ behavior: "smooth" });
          } catch (e) {
            status(e.message);
          }
        };
        card.append(b);
        if (requestedJob === j.id) {
          requestedJob = null;
          b.click();
        }
      }
      if (j.spec.operation === "reconstruction") {
        const gs = make("button", "Entrenar gaussianas");
        gs.onclick = () =>
          api(path + "/gaussian-splats", {
            reconstruction: j.id,
            quality: "standard",
          })
            .then(refresh)
            .catch((e) => status(e.message));
        card.append(gs);
        const b = make("button", "Calcular superficie aérea con GPS");
        b.onclick = () =>
          api(path + "/aerial-surfaces", { reconstruction: j.id, cell_m: 0.5 })
            .then(refresh)
            .catch((e) => status(e.message));
        card.append(b);
      }
      const links = make("div", "");
      for (const [n, id] of Object.entries(files)) {
        const a = make("a", n);
        a.href = path + "/assets/" + id;
        links.append(a);
      }
      card.append(links);
      const details = make("details", "");
      details.append(
        make("summary", "Mediciones"),
        make("pre", JSON.stringify(j.result.metrics, null, 2)),
      );
      card.append(details);
    } else {
      const action = ["cancelled", "failed"].includes(j.state)
        ? "retry"
        : "cancel";
      const b = make("button", action === "retry" ? "Reintentar" : "Cancelar");
      b.onclick = () =>
        api(path + "/jobs/" + j.id + "/" + action, {})
          .then(refresh)
          .catch((e) => status(e.message));
      card.append(b);
    }
    el("jobs").append(card);
  }
}
loadProjects().catch(() => {
  el("login").hidden = false;
});
setInterval(() => refresh().catch((e) => status(e.message)), 2500);
