import json
import threading
import unittest
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from bridge.server import create_server


class BridgeServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = create_server(port=0)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def test_health_and_dialogue(self):
        with urlopen(f"{self.base_url}/health") as response:
            self.assertEqual(json.load(response), {"status": "ok"})

        request = Request(
            f"{self.base_url}/dialogue",
            data=urlencode(
                {"npcid": "npc1", "npcname": "Firentis", "relation": "5"}
            ).encode("utf-8"),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        with urlopen(request) as response:
            self.assertEqual(response.headers.get_content_type(), "text/plain")
            self.assertEqual(
                response.read().decode("utf-8"),
                "Firentis: WSE2 connection successful.",
            )


if __name__ == "__main__":
    unittest.main()
