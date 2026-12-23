// The Stage3D runtime runs in an opaque-origin frame. Only the outer viewer holds the ticket.
export async function openStage({
  checked,
  manifest,
  project,
  job,
  ticket,
  report,
}) {
  const frame = document.createElement("iframe");
  frame.setAttribute("sandbox", "allow-scripts");
  frame.title = manifest.metrics.representation;
  frame.style =
    "position:absolute;inset:0;width:100%;height:100%;border:0;background:#202322";
  const main = document.querySelector("main");
  const data = await checked(
    "/v1/projects/" + project + "/assets/" + manifest.files["stage.bundle"],
  );
  const markup = await data.text();
  let ready = false;
  window.addEventListener("message", (e) => {
    if (
      e.source === frame.contentWindow &&
      e.origin === "null" &&
      e.data?.type === "stage-ready"
    ) {
      ready = true;
      document.body.dataset.ready = "true";
      report("WebGL2", "Flint Stage3D", "Renderer original del sketch");
    }
    if (e.source !== parent || e.data?.ticket !== ticket || !ready) return;
    if (e.data.command === "ping") {
      e.source.postMessage({ type: "flint-ready", job }, e.origin);
      report(
        "WebGL2",
        "Flint Stage3D",
        "Renderer original del sketch",
        e.origin,
      );
    } else if (["zoom", "orbit", "frame"].includes(e.data.command)) {
      frame.contentWindow.postMessage(
        { command: e.data.command, value: e.data.value },
        "*",
      );
    }
  });
  main.replaceChildren(frame);
  frame.srcdoc = markup;
}
