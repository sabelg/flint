export async function capture(addFlight, openProject) {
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
    choose.disabled = busy || (!!f && f.state !== "Uploading");
    const retry = f && ["Interrupted", "Failed", "Cancelled"].includes(f.state);
    const supported =
      f?.names.some((n) => /\.(mp4|mov)$/i.test(n)) ||
      f?.names.filter((n) => /\.(jpg|jpeg|png|tiff?)$/i.test(n)).length >= 3;
    build.disabled =
      !supported ||
      busy ||
      !f ||
      !f.count ||
      f.pending ||
      (!retry && f.state !== "Uploading");
    build.textContent = retry ? "Resume processing" : "Analyze and reconstruct";
    $("cancel").hidden = f?.state !== "Processing";
    $("detail").textContent = f
      ? f.count +
        (f.count === 1 ? " file  ·  " : " files  ·  ") +
        (f.state === "Uploading"
          ? supported && !f.pending
            ? "Ready to reconstruct"
            : "Waiting for media"
          : f.state)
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
      for (const [k, title] of Object.entries(f.products))
        link("/file/" + f.key + "/" + k, title);
    }
  }
  async function refresh(key = select.value) {
    const res = await fetch("/flights");
    if (!res.ok) throw Error("Check the SSH connection and reload.");
    const prior = flights;
    flights = await res.json();
    const ready = flights.filter((f) => f.state === "Ready" && f.products.glb);
    if (addFlight) ready.forEach(addFlight);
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
        ...flights.map((f) => new Option(f.key, f.key)),
      );
    }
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
        const response = await fetch("/upload/" + key + "?" + query, {
          method: "POST",
          headers: { "X-Flight": "1" },
          body,
        });
        if (!response.ok)
          throw Error(file.name + " · " + (await response.text()));
        return response.status;
      }
      if ((await send()) === 202) await send(bytes);
      progress(offset + bytes.byteLength);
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
  input.onchange = async () => {
    const list = [...input.files];
    if (!list.length) return;
    let key = select.value,
      done = 0,
      bar = $("progress");
    busy = true;
    render();
    bar.hidden = false;
    bar.value = 0;
    bar.max = list.reduce((s, f) => s + f.size, 0);
    try {
      if (!key) key = await post("/new");
      await refresh(key);
      for (let [i, file] of list.entries()) {
        msg.textContent = i + 1 + " of " + list.length + " · " + file.name;
        await upload(key, file, (n) => {
          bar.value = done + n;
          msg.textContent =
            i +
            1 +
            " of " +
            list.length +
            " · " +
            file.name +
            " · " +
            (n / 1048576).toFixed(1) +
            " / " +
            (file.size / 1048576).toFixed(1) +
            " MiB · " +
            Math.floor((100 * bar.value) / bar.max) +
            "%";
        });
        done += file.size;
      }
      msg.textContent = "Upload complete. Add more files or start the build.";
    } catch (e) {
      msg.textContent = e.message;
    } finally {
      busy = false;
      bar.hidden = true;
      input.value = "";
      await refresh(key);
    }
  };
  build.onclick = async () => {
    busy = true;
    render();
    msg.textContent = "";
    try {
      await post("/build/" + select.value);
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
