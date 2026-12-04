"""monitor/phase1.py tabs: another tracker (e.g. a GPU node's, through a tunnel) shown next to this run, without
replacing it; its last snapshot stays visible, marked stale, when it stops answering."""
import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from monitor import phase1 as p1


class FakeTracker:
    run = "tb21full_1112_1454b"

    def snapshot(self):
        return {"run": self.run, "local": True}


def serve(handler):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def remote_tracker(state):
    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            if state["down"]:
                return self.send_error(503)
            body = json.dumps({"run": "trainroll_1116", "done": state["done"]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    return H


def get(url):
    with urllib.request.urlopen(url, timeout=5) as r:
        return json.loads(r.read())


def test_tabs_list_this_run_first_and_proxy_the_others():
    state = {"down": False, "done": 3}
    rsrv, rurl = serve(remote_tracker(state))
    srv, url = serve(p1.make_handler(FakeTracker(), p1.RemoteTabs({"trainroll_1116": rurl}, timeout=2)))
    try:
        assert get(url + "/tabs.json") == {"tabs": ["tb21full_1112_1454b", "trainroll_1116"]}
        assert get(url + "/status.json") == {"run": "tb21full_1112_1454b", "local": True}       # this run, unchanged
        assert get(url + "/status.json?tab=tb21full_1112_1454b")["local"] is True
        assert get(url + "/status.json?tab=trainroll_1116") == {"run": "trainroll_1116", "done": 3}
        state.update(down=True)
        stale = get(url + "/status.json?tab=trainroll_1116")
        assert stale["done"] == 3 and "stale" in stale                                          # last good, marked
        with pytest.raises(urllib.error.HTTPError):
            get(url + "/status.json?tab=nope")
    finally:
        srv.shutdown()
        rsrv.shutdown()


def test_a_tab_that_never_answered_reports_an_error():
    tabs = p1.RemoteTabs({"node": "http://127.0.0.1:9"}, timeout=1)
    assert "not answering" in tabs.snapshot("node")["error"]


@pytest.mark.parametrize("spec", ["node", "node=", "=http://x", "node=ftp://x"])
def test_bad_tab_specs_are_refused(spec):
    with pytest.raises(ValueError):
        p1.parse_tabs([spec])


def test_page_has_the_tab_bar_and_queries_the_tab():
    html = (p1.HERE / "phase1.html").read_text()
    assert 'id="tabs"' in html and "/tabs.json" in html and 'qs.set("tab", t)' in html


def test_step_window_splits_trials_at_the_rollout_lines():
    ends = [100.0, 200.0]
    assert p1.step_window(ends, 1) == (float("-inf"), 100.0, False)
    assert p1.step_window(ends, 2) == (100.0, 200.0, False)
    assert p1.step_window(ends, 3) == (200.0, float("inf"), True)
    assert p1.folder_start("task__20261117-050232__abc") == 1794891752


def test_page_forwards_the_step_query():
    html = (p1.HERE / "phase1.html").read_text()
    assert 'qs.set("step", STEP)' in html
