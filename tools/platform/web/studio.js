const el = (id) => document.getElementById(id);
let revision = "";
if (innerWidth > 780) {
  document.body.classList.add("hide-inspector");
  el("inspector").setAttribute("aria-pressed", "false");
}
fetch("/v1/build", { cache: "no-store" })
  .then((r) => r.json())
  .then((info) => {
    revision = info.revision;
    if (!window.isSecureContext && info.https_url) {
      const target = new URL(info.https_url);
      target.search = location.search;
      el("secure").href = target.href;
      el("secure").hidden = false;
    }
  })
  .catch(() => {});
let manualShots = [],
  displayedJob = null;
function showEvidence(motion) {
  if (!displayedJob?.visual_review) return;
  const review = displayedJob.visual_review;
  const id = motion ? review.recording : review.comparison;
  if (!id) return;
  const media = document.createElement(motion ? "video" : "img");
  if (motion) {
    media.controls = true;
    media.playsInline = true;
    media.preload = "metadata";
  } else media.alt = "Comparación visual de " + el("title").textContent;
  media.src = base() + "/assets/" + id;
  el("reviewMedia").replaceChildren(
    media,
    make("figcaption", review.observation),
  );
  el("reviewStill").setAttribute("aria-pressed", String(!motion));
  el("reviewMotion").setAttribute("aria-pressed", String(motion));
}
el("openReview").onclick = () => {
  el("reviewMotion").hidden = !displayedJob?.visual_review?.recording;
  showEvidence(false);
  el("reviewDialog").showModal();
};
el("reviewDialog").onclose = () => el("reviewMedia").replaceChildren();
el("reviewStill").onclick = () => showEvidence(false);
el("reviewMotion").onclick = () => showEvidence(true);
window.addEventListener("message", async (e) => {
  const frame = el("preview").querySelector("iframe");
  if (
    frame &&
    e.origin === location.origin &&
    e.source === frame.contentWindow &&
    e.data?.type === "flint-render" &&
    e.data.job === displayedJob?.id
  ) {
    el("renderInfo").textContent = [
      e.data.backend,
      e.data.profile,
      e.data.transport,
      e.data.build,
    ].join(" · ");
    el("renderInfo").title = e.data.reason || "";
    return;
  }
  if (
    frame &&
    e.origin === location.origin &&
    e.source === frame.contentWindow &&
    e.data?.type === "flint-native" &&
    e.data.job === displayedJob?.id
  ) {
    try {
      const { job, model, camera, environment, exposure, sun } = e.data;
      await api(base() + "/production-renders", {
        source_job: job,
        model,
        camera,
        environment,
        exposure,
        sun,
        resolution: "production",
      });
      document.body.classList.remove("hide-inspector");
      el("inspector").setAttribute("aria-pressed", "true");
      status("Generando PNG 4K con Flint en el servidor");
      jobSignature = "";
      setTab("resultados");
    } catch (error) {
      status(error.message);
    }
    return;
  }
  if (
    e.origin === location.origin &&
    frame &&
    e.source === frame.contentWindow &&
    e.data?.type === "flint-scale" &&
    e.data.job === displayedJob?.id
  ) {
    try {
      const { job, model, point_a, point_b, distance_mm } = e.data;
      const j = await api(base() + "/metric-models", {
        source_job: job,
        model,
        point_a,
        point_b,
        distance_mm,
        reference: "Medición introducida en Studio",
      });
      requestedJob = j.id;
      jobSignature = "";
      setTab("resultados");
      status("Escala guardada como nueva versión");
    } catch (err) {
      status(err.message);
    }
    return;
  }
  if (
    e.origin === location.origin &&
    frame &&
    e.source === frame.contentWindow &&
    e.data?.type === "flint-proposal" &&
    e.data.job === displayedJob?.id
  ) {
    try {
      const j = await api(base() + "/terrain-proposals", {
        survey: e.data.survey,
        elements: e.data.elements,
      });
      requestedJob = j.id;
      jobSignature = "";
      setTab("resultados");
      status("Propuesta guardada");
    } catch (err) {
      status(err.message);
    }
    return;
  }
  if (
    e.origin !== location.origin ||
    !frame ||
    e.source !== frame.contentWindow ||
    e.data?.type !== "flint-design" ||
    e.data.job !== displayedJob?.id ||
    displayedJob.spec.operation !== "customization"
  )
    return;
  const { operation, ...spec } = displayedJob.spec;
  try {
    const j = await api(base() + "/customizations", {
      ...spec,
      angle_deg: e.data.angle_deg,
      offset_y_mm: e.data.offset_y_mm,
    });
    requestedJob = j.id;
    jobSignature = "";
    setTab("resultados");
    status("Nueva versión guardada");
  } catch (err) {
    status(err.message);
  }
});
let requestedJob = new URLSearchParams(location.search).get("job");
for (let deg = 0; deg < 360; deg += 30)
  el("sector").add(new Option(deg + "°", deg));
for (const name of ["library", "inspector"]) {
  el(name).onclick = () => {
    if (
      matchMedia("(max-width:780px)").matches &&
      name === "library" &&
      !document.body.classList.contains("hide-inspector")
    ) {
      document.body.classList.add("hide-inspector");
      document.body.classList.remove("hide-library");
      el("inspector").setAttribute("aria-pressed", "false");
      el("library").setAttribute("aria-pressed", "true");
      return;
    }
    const closed = document.body.classList.toggle("hide-" + name);
    el(name).setAttribute("aria-pressed", String(!closed));
  };
}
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
  el("approvedHeader").hidden = !list.some((p) => p.approved);
  el("candidateHeader").hidden = !list.some((p) => p.curated && !p.approved);
  el("approvedProjects").replaceChildren();
  el("projects").replaceChildren();
  el("unlisted").replaceChildren();
  function select(p, initial = false) {
    if (!initial) {
      requestedJob = null;
      history.replaceState(
        null,
        "",
        "?" + new URLSearchParams({ project: p.id }),
      );
    }
    displayedJob = null;
    el("openReview").hidden = true;
    el("renderInfo").textContent = revision;
    manualShots = [];
    el("files").value = "";
    el("logo").value = "";
    showCoverage();
    project = p.id;
    el("title").textContent = p.name;
    el("active").hidden = false;
    el("preview").replaceChildren();
    el("jobs").replaceChildren();
    for (const b of document.querySelectorAll(
      "#approvedProjects button, #projects button, #unlisted button",
    ))
      b.classList.toggle("sel", b.dataset.id === p.id);
    jobSignature = "";
    setTab("resultados");
  }
  for (const p of list) {
    const b = make("button", p.name);
    b.dataset.id = p.id;
    b.onclick = () => select(p);
    el(
      p.approved ? "approvedProjects" : p.curated ? "projects" : "unlisted",
    ).append(b);
  }
  const chosen =
    list.find(
      (p) =>
        p.id ===
        (preferred || new URLSearchParams(location.search).get("project")),
    ) || list[0];
  if (chosen) select(chosen, true);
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
el("op").addEventListener(
  "change",
  () => (el("maskLabel").hidden = el("op").value !== "foreground-masks"),
);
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
  if (op === "foreground-masks")
    body.rectangle = el("maskBox").value.split(",").map(Number);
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
    shape: el("shape").value,
    offset_y_mm: +el("offsetY").value,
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
  customization: "Producto personalizado",
  masks: "Máscaras de primer plano",
  scale: "Modelo con referencia métrica",
  analysis: "Análisis de captura",
  video: "Fotogramas seleccionados",
  reconstruction: "Cámaras y nube dispersa",
  dense: "Superficie fotográfica densa",
  tiles: "Terreno por regiones",
  site_plan: "Propuesta de terreno",
  terrain: "Modelo de elevación",
  model: "Modelo importado",
  gaussian: "Gaussian Splatting",
  aerial: "Ortomosaico y superficie",
  reference_scene: "Yokohama · Real PLATEAU LOD3",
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
    [list, selection] = await Promise.all([
      api(path + "/jobs"),
      api(path + "/presentation"),
    ]);
  if (path !== base()) return;
  for (const key of new Set(
    [requestedJob, selection.approved, selection.candidate].filter(Boolean),
  )) {
    if (!list.some((job) => job.id === key)) {
      try {
        list.push(await api(path + "/jobs/" + key));
      } catch (error) {
        status(error.message);
      }
    }
  }
  if (path !== base()) return;
  const sig = JSON.stringify([
    selection,
    list.map((j) => [j.id, j.state, j.stage, j.visual_review?.id]),
  ]);
  if (sig === jobSignature) return;
  jobSignature = sig;
  el("jobs").replaceChildren();
  el("pastJobs").replaceChildren();
  const primary = selection.approved || selection.candidate;
  el("releaseLabel").textContent = selection.approved
    ? "Versión aprobada para presentación"
    : selection.candidate
      ? "Candidata · pendiente de tu aprobación visual"
      : "Proyecto de laboratorio";
  if (!list.length)
    el("jobs").append(make("p", "Todavía no hay trabajos en este proyecto."));
  const visual = list.filter(
    (j) =>
      j.result?.scene_profile ||
      Object.keys(j.result?.files || {}).some((n) => /\.(glb|splat)$/.test(n)),
  );
  if (!requestedJob && !el("preview").firstChild) {
    requestedJob = primary;
  }
  for (const j of list) {
    const card = make("div", "");
    card.className = "job";
    card.append(
      make(
        "strong",
        j.display?.title || names[j.spec.operation] || j.spec.operation,
      ),
      make(
        "small",
        new Date(j.created * 1000).toLocaleString() +
          " · " +
          (j.error || j.stage),
      ),
    );
    if (j.result) {
      const files = j.result.files;
      if (j.spec.operation === "production") {
        for (const [name, id] of Object.entries(files).filter(([key]) =>
          /\.(png|mp4)$/.test(key),
        )) {
          const a = make(
            "a",
            name.endsWith(".png")
              ? "Abrir renderizado PNG"
              : "Abrir recorrido MP4",
          );
          a.target = "_blank";
          a.rel = "noopener";
          a.href = path + "/assets/" + id;
          card.append(a);
        }
      }
      if (
        j.result.scene_profile ||
        Object.keys(files).some((n) => /\.(glb|splat)$/.test(n))
      ) {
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
            displayedJob = j;
            el("openReview").hidden = !j.visual_review;
            frame.src = t.viewer;
            frame.title = "Visor 3D";
            el("preview").replaceChildren(frame);
            frame.allowFullscreen = true;
            for (const entry of el("jobs").children)
              entry.classList.remove("viewing");
            card.classList.add("viewing");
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
        const dense = make("button", "Reconstruir superficie densa");
        dense.onclick = () =>
          api(path + "/dense-surfaces", {
            reconstruction: j.id,
            resolution: 640,
          })
            .then(refresh)
            .catch((e) => status(e.message));
        card.append(dense, gs);
        const b = make("button", "Reconstruir DSM y ortomosaico");
        b.onclick = () =>
          api(path + "/dense-surfaces", {
            reconstruction: j.id,
            georeference: true,
            cell_m: 0.5,
          })
            .then(refresh)
            .catch((e) => status(e.message));
        card.append(b);
      }
      if (files["survey.glb"]) {
        const tiles = make("button", "Preparar navegación por regiones");
        tiles.onclick = () =>
          api(path + "/terrain-tiles", { survey: j.id })
            .then(refresh)
            .catch((e) => status(e.message));
        card.append(tiles);
      }
      if (j.spec.operation === "video") {
        const convert = make("button", "Reconstruir desde fotogramas");
        convert.onclick = async () => {
          try {
            const manifest = await api(path + "/captures/" + j.spec.capture);
            const capture = await api(path + "/captures", {
              source: manifest.source,
              license: manifest.license,
              kind: manifest.kind,
              assets: Object.entries(files)
                .filter(([n]) => n.endsWith(".jpg"))
                .map(([, id]) => id),
              metadata: {
                source_capture: j.spec.capture,
                frame_selection: j.id,
              },
            });
            await api(path + "/reconstructions", {
              capture: capture.id,
              profile: "standard",
            });
            await refresh();
          } catch (e) {
            status(e.message);
          }
        };
        card.append(convert);
      }
      if (j.spec.operation === "masks") {
        const use = make("button", "Reconstruir con estas máscaras");
        use.onclick = () =>
          api(path + "/reconstructions", {
            capture: j.spec.capture,
            mask_job: j.id,
            profile: "standard",
          })
            .then(refresh)
            .catch((e) => status(e.message));
        card.append(use);
      }
      const links = make("div", "");
      for (const [n, id] of Object.entries(files)) {
        const a = make("a", n);
        a.href = path + "/assets/" + id;
        links.append(a);
      }
      if (j.visual_review) {
        const r = j.visual_review;
        card.append(make("p", r.observation));
        for (const [label, id] of [
          ["Comparativa visual", r.comparison],
          ["Órbita completa", r.orbit],
          ["Vídeo de manipulación", r.recording],
        ]) {
          if (!id) continue;
          const a = make("a", label);
          a.href = path + "/assets/" + id;
          links.prepend(a);
        }
      }
      const assessment = j.visual_review ? null : j.assessment;
      if (assessment)
        card.append(
          make(
            "small",
            (assessment.quality === "intermediate"
              ? "Resultado intermedio"
              : "Calidad pendiente de revisión") +
              (assessment.coverage_fraction == null
                ? ""
                : " · cobertura " +
                  (assessment.coverage_fraction * 100).toFixed(1) +
                  " %"),
          ),
        );
      const details = make("details", "");
      details.append(
        make("summary", "Archivos y mediciones"),
        links,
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
    if (visual.includes(j) && j.state === "done") {
      const approve =
        selection.candidate === j.id && selection.approved !== j.id;
      if (approve || selection.candidate !== j.id) {
        const btn = make(
          "button",
          approve ? "Aprobar para presentación" : "Proponer para revisión",
        );
        btn.onclick = async () => {
          if (approve && (!displayedJob || displayedJob.id !== j.id)) {
            status("Abre la candidata para revisarla primero.");
            return;
          }
          if (
            approve &&
            !confirm("¿Apruebas esta versión para presentación comercial?")
          )
            return;
          try {
            await api(path + "/presentation", {
              job: j.id,
              status: approve ? "approved" : "candidate",
            });
            await loadProjects(project);
          } catch (error) {
            status(error.message);
          }
        };
        card.append(btn);
      }
    }
    el(
      [selection.approved, selection.candidate].includes(j.id) ||
        (j.spec.operation === "production" &&
          [selection.approved, selection.candidate, displayedJob?.id].includes(
            j.spec.source_job,
          ))
        ? "jobs"
        : "pastJobs",
    ).append(card);
  }
}
loadProjects().catch(() => {
  el("login").hidden = false;
});
setInterval(() => refresh().catch((e) => status(e.message)), 2500);
