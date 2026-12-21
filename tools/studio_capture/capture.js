export async function capture(addFlight, openProject, updateRegistry) {
  const $ = (id) => document.getElementById(id);
  let busy = false,
    flights = [],
    first = true;
  const select = $("flight"),
    choose = $("choose"),
    build = $("build"),
    input = $("files"),
    msg = $("msg");
  function render() {
    let f = flights.find((x) => x.key === select.value);
    select.disabled = busy;
    choose.disabled =
      busy || !!f?.importing || (!!f && f.state !== "Uploading");
    if ($("pickFolder")) {
      $("pickFolder").disabled = choose.disabled;
      $("server").disabled =
        choose.disabled || !$("inbox").value || !!f?.pending;
      $("projectName").hidden = !!f;
      $("extend").hidden = f?.state !== "Ready";
      $("extend").disabled = busy;
      $("captureQuality").disabled = choose.disabled;
      if (f && f.state !== "Uploading")
        $("captureQuality").value =
          f.profile === "Legacy" ? "Balanced" : f.profile;
    }
    const retry = f && ["Interrupted", "Failed", "Cancelled"].includes(f.state);
    const supported =
      f?.names.some((n) => /\.(mp4|mov|m4v|mkv)$/i.test(n)) ||
      f?.names.filter((n) => /\.(jpg|jpeg|png|tiff?)$/i.test(n)).length >= 3;
    build.disabled =
      !supported ||
      f?.importing ||
      busy ||
      !f ||
      !f.count ||
      f.pending ||
      (!retry && f.state !== "Uploading");
    build.textContent = retry ? "Resume processing" : "Analyze and reconstruct";
    $("cancel").hidden = f?.state !== "Processing";
    $("detail").textContent = f
      ? (f.importing ? "Importing · " : "") +
        f.count +
        (f.count === 1 ? " file  ·  " : " files  ·  ") +
        (f.state === "Uploading"
          ? supported && !f.pending
            ? "Ready to reconstruct"
            : "Waiting for media"
          : f.state +
            (f.elapsed != null
              ? " · " +
                Math.floor(f.elapsed / 60) +
                "m " +
                (f.elapsed % 60) +
                "s"
              : ""))
      : "Select files from your Mac to start a new flight.";
    $("savedFiles").hidden = !f || !f.count;
    $("names").textContent = f ? f.names.join("\n") : "";
    $("links").replaceChildren();
    if (!f) return;
    if (f.pending)
      $("detail").textContent +=
        " · " +
        (f.partialBytes / 1048576).toFixed(1) +
        " MiB pending. Let the upload finish or reselect the same original to resume.";
    if (!supported && !f.pending)
      $("detail").textContent +=
        " · Add a video or three overlapping photographs.";
    if (f.state !== "Uploading") {
      let p = document.createElement("p");
      p.textContent =
        f.state === "Ready"
          ? "In Assets • " + f.key + ".glb"
          : [f.stage, f.last].filter(Boolean).join(" · ") ||
            "Preparing inputs…";
      $("links").append(p);
      if (f.quality) {
        const note = document.createElement("p");
        note.textContent = f.quality;
        $("links").append(note);
      }
      const link = (url, title) => {
        const a = document.createElement("a");
        a.href = url;
        a.textContent = title;
        a.target = "_blank";
        a.rel = "noopener";
        $("links").append(a);
      };
      if (openProject && f.state === "Ready" && f.products.glb) {
        const inspect = document.createElement("button");
        inspect.textContent = "Edit a copy";
        inspect.onclick = () => openProject(f.key);
        $("links").append(inspect);
      }
      if (f.state === "Ready" && f.layers)
        link("/review/" + f.key, "Explore terrain and contours ↗");
      if (f.products.surface)
        link("/review/" + f.key + "?surface", "Explore textured surface ↗");
      for (const [k, title] of Object.entries(f.products))
        link("/file/" + f.key + "/" + k, title);
    }
  }
  async function refresh(key = select.value) {
    const res = await fetch("/flights", { signal: AbortSignal.timeout(12000) });
    if (!res.ok) throw Error("Check the SSH connection and reload.");
    const prior = flights;
    flights = await res.json();
    const ready = flights.filter((f) => f.state === "Ready" && f.products.glb);
    if (addFlight)
      flights
        .filter((f) => ready.includes(f) || f.inspection?.length)
        .forEach(addFlight);
    updateRegistry?.(flights);
    const done = ready.find((f) =>
      prior.some((p) => p.key === f.key && p.state === "Processing"),
    );
    if (done)
      msg.textContent =
        "Terrain ready · Open the generated asset or inspect its contour layers.";
    const active = flights.find((f) => f.state === "Processing");
    if ($("jobs"))
      $("jobs").textContent = active
        ? active.stage
        : ready.length +
          " ready · " +
          flights.filter((f) => f.pending).length +
          " uploads pending";
    if (
      first &&
      flights.length &&
      ["Uploading", "Processing"].includes(flights[0].state)
    )
      key = flights[0].key;
    first = false;
    if (
      !select.options.length ||
      [...select.options].map((o) => o.value).join() !==
        ["", ...flights.map((f) => f.key)].join()
    ) {
      select.replaceChildren(
        new Option("New flight", ""),
        ...flights.map(
          (f) => new Option((f.title || f.key) + " · " + f.state, f.key),
        ),
      );
    }
    flights.forEach(
      (f, i) =>
        (select.options[i + 1].textContent =
          (f.title || f.key) + " · " + f.state),
    );
    select.value = key;
    render();
  }
  select.onchange = () => {
    msg.textContent = "";
    render();
  };
  async function post(path) {
    let res = await fetch(path, {
        method: "POST",
        headers: { "X-Flight": "1" },
      }),
      text = await res.text();
    if (!res.ok) throw Error(text);
    return text;
  }
  async function upload(key, file, progress) {
    const chunk = 8 * 1024 * 1024;
    if (!file.size) throw Error("Empty input file");
    for (let offset = 0; offset < file.size; offset += chunk) {
      const bytes = await file.slice(offset, offset + chunk).arrayBuffer();
      const hash = await crypto.subtle.digest("SHA-256", bytes);
      const digest = Array.from(new Uint8Array(hash), (n) =>
        n.toString(16).padStart(2, "0"),
      ).join("");
      const query = new URLSearchParams({
        name: file.name,
        total: file.size,
        offset,
        digest,
      });
      async function send(body) {
        for (let attempt = 0; ; attempt++) {
          let response;
          try {
            response = await fetch("/upload/" + key + "?" + query, {
              method: "POST",
              headers: { "X-Flight": "1" },
              body,
              signal: AbortSignal.timeout(120000),
            });
            if (response.ok) return response.status;
            throw Error(await response.text());
          } catch (error) {
            if (attempt === 4 || (response && response.status < 500))
              throw Error(
                file.name +
                  " · " +
                  error.message +
                  " · Reselect the same files to resume.",
              );
            await new Promise((done) => setTimeout(done, 500 * 2 ** attempt));
          }
        }
      }
      const sent = (await send()) === 202;
      if (sent) await send(bytes);
      progress(offset + bytes.byteLength, sent ? bytes.byteLength : 0);
    }
  }
  $("cancel").onclick = async () => {
    try {
      msg.textContent = await post("/cancel/" + select.value);
    } catch (e) {
      msg.textContent = e.message;
    }
  };
  choose.onclick = () => input.click();
  const create = (title) =>
    post(
      "/new?" +
        new URLSearchParams({ title: title || $("projectName")?.value || "" }),
    );
  async function transfer(files) {
    if (choose.disabled) return;
    const list = files.filter(
      (f) =>
        f.size &&
        !f.name.startsWith(".") &&
        !f.webkitRelativePath
          ?.split("/")
          .some((x) => x.startsWith(".") || x === "__MACOSX") &&
        (/\.(mp4|mov|m4v|mkv|jpe?g|tiff?|png|srt|gpx)$/i.test(f.name) ||
          ["camera.json", "gcp_list.txt"].includes(f.name)),
    );
    if (!list.length) {
      msg.textContent = "No supported media selected.";
      return;
    }
    if (new Set(list.map((f) => f.name)).size !== list.length) {
      msg.textContent =
        "Use unique filenames across folders to keep telemetry paired.";
      return;
    }
    let key = select.value,
      bar = $("progress"),
      next = 0,
      completed = 0,
      sent = 0,
      failure;
    busy = true;
    render();
    bar.hidden = false;
    bar.value = 0;
    bar.max = list.reduce((sum, f) => sum + f.size, 0);
    try {
      if (!key) key = await create();
      await refresh(key);
      const started = performance.now();
      async function channel() {
        while (!failure && next < list.length) {
          const file = list[next++];
          let previous = 0;
          try {
            await upload(key, file, (n, bytes) => {
              sent += bytes;
              bar.value += n - previous;
              previous = n;
              const rate = (sent * 1000) / (performance.now() - started);
              msg.textContent =
                completed +
                "/" +
                list.length +
                " complete · " +
                file.name +
                " " +
                Math.floor((100 * n) / file.size) +
                "% · overall " +
                Math.floor((100 * bar.value) / bar.max) +
                "%" +
                (rate > 0
                  ? " · " +
                    (rate / 1048576).toFixed(1) +
                    " MiB/s · ~" +
                    Math.ceil((bar.max - bar.value) / rate) +
                    "s left"
                  : " · checking stored chunks");
            });
            completed++;
          } catch (error) {
            failure = error;
          }
        }
      }
      const count = Math.min(
        4,
        Math.max(1, Number($("concurrency")?.value) || 1),
      );
      await Promise.all(Array.from({ length: count }, channel));
      if (failure) throw failure;
      msg.textContent =
        completed +
        " files verified · " +
        (files.length - list.length) +
        " ignored. Add media or start reconstruction.";
    } catch (e) {
      msg.textContent = e.message;
    } finally {
      busy = false;
      bar.hidden = true;
      await refresh(key);
    }
  }
  for (const field of [input, $("folderFiles")].filter(Boolean))
    field.onchange = () => {
      const files = [...field.files];
      field.value = "";
      transfer(files);
    };
  if ($("pickFolder")) {
    const pane = $("reality");
    $("pickFolder").onclick = () => $("folderFiles").click();
    pane.ondragover = (e) => {
      e.preventDefault();
      if (!choose.disabled) pane.classList.add("dragging");
    };
    pane.ondragleave = () => pane.classList.remove("dragging");
    pane.ondrop = (e) => {
      e.preventDefault();
      pane.classList.remove("dragging");
      transfer([...e.dataTransfer.files]);
    };
    async function folders() {
      const names = await (
        await fetch("/inbox", { signal: AbortSignal.timeout(8000) })
      ).json();
      const prior = $("inbox").value;
      $("inbox").replaceChildren(
        ...(names.length ? names : ["No folders in FlintCaptureInbox"]).map(
          (n) => new Option(n, names.length ? n : ""),
        ),
      );
      if (names.includes(prior)) $("inbox").value = prior;
      render();
    }
    folders().catch((e) => (msg.textContent = e.message));
    $("inbox").onfocus = () =>
      folders().catch((e) => (msg.textContent = e.message));
    async function fromServer(extend) {
      let key = select.value;
      const source = $("inbox").value;
      busy = true;
      render();
      msg.textContent = "Importing and checking originals…";
      try {
        const params = extend ? { parent: key } : { source };
        if (extend || !key)
          key = await create(
            extend
              ? (flights.find((f) => f.key === key).title || key) +
                  " · continued"
              : $("projectName").value || source,
          );
        await refresh(key);
        msg.textContent = await post(
          "/import/" + key + "?" + new URLSearchParams(params),
        );
      } catch (e) {
        msg.textContent = e.message;
      } finally {
        busy = false;
        await refresh(key);
      }
    }
    $("server").onclick = () => fromServer(false);
    $("extend").onclick = () => fromServer(true);
  }
  build.onclick = async () => {
    busy = true;
    render();
    msg.textContent = "";
    try {
      await post(
        "/build/" +
          select.value +
          "?profile=" +
          ($("captureQuality")?.value || "Balanced"),
      );
    } catch (e) {
      msg.textContent = e.message;
    } finally {
      busy = false;
      await refresh();
    }
  };
  await refresh();
  setInterval(() => {
    if (!busy && !document.hidden)
      refresh().catch((e) => (msg.textContent = e.message));
  }, 4500);
}
