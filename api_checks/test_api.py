"""Endpoint tests with a controlled inference engine. No private assets required."""
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch
from types import SimpleNamespace
import httpx
import retina_api as api

A, B = "MobileNetV2 U-Net", "Attention U-Net"


class Endpoints(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test")
        self.addAsyncCleanup(self.client.aclose)
        self.loader = SimpleNamespace(DEFAULT_MODEL=A, MODEL_REGISTRY={n: {"parameters": 1} for n in (A,B)},
                                      get_available_models=lambda: [A,B])
        self.enterContext(patch.object(api, "registry", return_value=self.loader))
        self.decoder = self.enterContext(patch.object(api, "decode", return_value=[]))
        self.engine = self.enterContext(patch.object(api, "analyzer", side_effect=self.make_engine))
        self.status = "success"

    def make_engine(self, name):
        return SimpleNamespace(predict=lambda image: dict(model=name, status=self.status,
            vertical_cdr=.65, horizontal_cdr=.7, area_ratio=.45, processing_time_ms=10,
            warnings=[], threshold_exceeded=True, overlay=b"private pixels"))

    async def post(self, url="/predict", kind="image/png", data=b"fake", **fields):
        return await self.client.post(url, files={"file": ("demo.png", data, kind)},
                                      data={"authorized": "true", **fields})

    async def test_health_and_models(self):
        self.assertEqual((await self.client.get("/health")).json()["status"], "ok")
        self.assertEqual(len((await self.client.get("/models")).json()["models"]), 2)
        self.engine.assert_not_called()

    async def test_single(self):
        r = await self.post()
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers["cache-control"], "no-store")
        self.assertEqual(r.json()["model"], A)
        self.assertEqual(r.json()["vertical_cdr"], .65)
        self.assertTrue(r.json()["research_only"])
        self.assertNotIn("threshold_exceeded", r.json())
        self.assertNotIn("overlay", r.json())

    async def test_compare(self):
        r = await self.post("/compare", models=[B,A])
        self.assertEqual([x["model"] for x in r.json()], [B,A])
        self.decoder.assert_called_once()

    async def test_bad_selection(self):
        for names in ([A], [B,B], [A,"unknown"]):
            self.assertEqual((await self.post("/compare", models=names)).status_code, 422)
        self.engine.assert_not_called()

    async def test_no_consent(self):
        self.assertEqual((await self.post(authorized="false")).status_code, 403)
        self.decoder.assert_not_called()

    async def test_invalid_input(self):
        self.assertEqual((await self.post(kind="text/plain")).status_code, 415)
        self.assertEqual((await self.post(data=b"")).status_code, 422)
        with patch.object(api, "LIMIT", 2):
            self.assertEqual((await self.post()).status_code, 413)
        self.decoder.side_effect = ValueError("private path")
        r = await self.post()
        self.assertEqual(r.status_code, 422)
        self.assertNotIn("private path", r.text)

    async def test_unavailable(self):
        self.loader.get_available_models = lambda: []
        self.assertEqual((await self.post()).status_code, 503)

    async def test_review(self):
        self.status = "needs_review"
        r = await self.post()
        self.assertEqual(r.json()["status"], self.status)
        for key in ("vertical_cdr","horizontal_cdr","area_ratio"):
            self.assertIsNone(r.json()[key])

    async def test_model_failure(self):
        self.engine.side_effect = RuntimeError("private checkpoint path")
        r = await self.post()
        self.assertEqual(r.status_code, 503)
        self.assertNotIn("private checkpoint path", r.text)

    async def test_wrong_model(self):
        self.engine.side_effect = lambda name: self.make_engine(B)
        self.assertEqual((await self.post()).status_code, 500)
