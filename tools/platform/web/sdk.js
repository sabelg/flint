// Set src to the scoped viewer URL minted by the client application's backend.
class FlintViewer extends HTMLElement {
  set src(value) {
    this.setAttribute("src", value);
  }
  get src() {
    return this.getAttribute("src");
  }
  static observedAttributes = ["src"];
  connectedCallback() {
    this.render();
  }
  attributeChangedCallback() {
    if (this.isConnected) this.render();
  }
  disconnectedCallback() {
    this.stop?.();
  }
  render() {
    this.stop?.();
    this.replaceChildren();
    if (!this.getAttribute("src")) return;
    const url = new URL(this.getAttribute("src"), document.baseURI);
    if (!["https:", "http:"].includes(url.protocol) || !url.hash)
      throw Error("Expected a signed Flint viewer URL");
    const iframe = document.createElement("iframe");
    iframe.title = "Flint 3D";
    iframe.style = "width:100%;height:100%;min-height:280px;border:0";
    iframe.allowFullscreen = true;
    iframe.referrerPolicy = "no-referrer";
    this.send = (command, value) =>
      iframe.contentWindow?.postMessage(
        { ticket: url.hash.slice(1), command, value },
        url.origin,
      );
    let interval,
      count = 0;
    const receive = (e) => {
      if (
        e.origin === url.origin &&
        e.source === iframe.contentWindow &&
        [
          "flint-design",
          "flint-proposal",
          "flint-scale",
          "flint-render",
          "flint-native",
        ].includes(e.data?.type)
      )
        this.dispatchEvent(new CustomEvent(e.data.type, { detail: e.data }));
      if (
        e.origin === url.origin &&
        e.source === iframe.contentWindow &&
        e.data?.type === "flint-ready"
      ) {
        clearInterval(interval);
        this.dispatchEvent(
          new CustomEvent("flint-ready", { detail: { job: e.data.job } }),
        );
      }
    };
    window.addEventListener("message", receive);
    iframe.onload = () => {
      interval = setInterval(() => {
        this.send("ping");
        if (++count > 120) clearInterval(interval);
      }, 250);
    };
    this.stop = () => {
      clearInterval(interval);
      window.removeEventListener("message", receive);
    };
    iframe.src = url.href;
    this.append(iframe);
  }
  terrainLayer(value) {
    this.send?.("terrainLayer", value);
  }
  contourInterval(metres) {
    this.send?.("contourInterval", metres);
  }
  quality(value) {
    this.send?.("quality", value);
  }
  frame() {
    this.send?.("frame");
  }
  camera(view) {
    this.send?.("camera", view);
  }
  lighting(preset) {
    this.send?.("lighting", preset);
  }
  orbit(degrees) {
    this.send?.("orbit", degrees);
  }
  zoom(factor) {
    this.send?.("zoom", factor);
  }
  component(name, fraction) {
    this.send?.("component", { name, fraction });
  }
  setPose(fraction) {
    this.send?.("pose", fraction);
  }
}
if (!customElements.get("flint-viewer"))
  customElements.define("flint-viewer", FlintViewer);
