"""Exercise the exported Hilux diagnostic bench offline in a phone viewport."""
import json
import sys
import time
from pathlib import Path

from web_runtime_check import chrome


def check(executable, page):
    with chrome(executable) as api:
        api.call("Page.enable")
        api.call("Network.enable")
        api.call("Network.emulateNetworkConditions", offline=True, latency=0,
                 downloadThroughput=0, uploadThroughput=0)
        api.call("Emulation.setDeviceMetricsOverride", width=390, height=844,
                 deviceScaleFactor=1, mobile=True)
        api.call("Page.navigate", url=page.resolve().as_uri() + "?code=p0118")
        js = api.evaluate
        deadline = time.monotonic() + 30
        while not js("document.querySelector('#signal')?.textContent"):
            assert not js("document.querySelector('#error')?.textContent")
            if time.monotonic() > deadline:
                raise AssertionError("Diagnostic deep link did not load")
            time.sleep(.1)

        def click(selector):
            js(f"document.querySelector({json.dumps(selector)}).click()")

        def lookup(code):
            js(f"document.querySelector('#dtc').value={json.dumps(code)}")
            js("document.querySelector('#caseLookup').requestSubmit()")

        def reading():
            return js("document.querySelector('#signal').textContent")

        assert js("document.querySelector('#inspector').classList.contains('open')")
        assert js("document.querySelector('#caseTitle').textContent.startsWith('P0118')")
        for code, healthy, failed in [
            ("P0117", "85 °C", "140 °C"), ("P0118", "85 °C", "-40 °C"),
            ("P0192", "1.55 V", "0.20 V"), ("P0193", "1.55 V", "4.95 V"),
        ]:
            lookup(" " + code.lower() + " ")
            assert reading() == healthy
            for source in (1, 2):
                js(f"document.querySelector('#cause').value={source}")
                js("document.querySelector('#cause').dispatchEvent(new Event('change'))")
                assert reading() == failed
                click("#substitute")
                assert reading() == (healthy if source == 1 else failed)
                click("#substitute")
                assert reading() == failed
            click("#driveTab")
            assert js(f"document.querySelector('#roadFault').textContent.includes('{code}')")
            click("#shopTab")
            names = js("[...document.querySelector('#components').children].map(b=>b.textContent)")
            for index, name in enumerate(names, 1):
                click(f"#components button:nth-child({index})")
                assert js("document.querySelector('#partname').textContent") == name
                assert js("document.querySelector('#isolate').getAttribute('aria-pressed')") == "true"
                click("#drawer")
        lookup("P0118")
        js("document.querySelector('#ect-trace').open=true")
        js("var cause=document.querySelector('#cause');cause.value='2';cause.onchange()")
        for i, witness in enumerate(("conducts","open between","−40 °C"),1):
            click(f"#ect-stations button:nth-child({i})")
            assert witness in js("document.querySelector('#ect-reading').textContent")
            click("#drawer")
        for invalid, message in [("P0999", "No Hilux scenario"), ("P0", "five-character")]:
            lookup(invalid)
            assert js("document.querySelector('#caseDetails').hidden")
            assert message in js("document.querySelector('#caseMessage').textContent")
            assert js("document.querySelector('#roadFault').hidden")
        assert js("document.documentElement.scrollWidth <= innerWidth")
        assert not js("document.querySelector('#error')?.textContent")


if __name__ == "__main__":
    check(sys.argv[1], Path(sys.argv[2]))
    print("Passed four DTCs, eight causes, substitution, 3D part selection, reset and mobile deep link.")
