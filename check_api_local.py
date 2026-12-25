"""Run locally from the project root. No network or separate server required."""
import asyncio
import math
from pathlib import Path
import httpx
from retina_api import app, registry, decode


async def check():
    loader = registry()
    names = list(loader.MODEL_REGISTRY)
    if len(names) != 4 or set(loader.get_available_models()) != set(names):
        raise SystemExit("All four registered checkpoints are required for this test.")
    data = Path("assets/demo_fundus.png").read_bytes()
    image = decode(data)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://local") as client:
        response = await client.post("/compare", data={"models": names, "authorized": "true"},
                                     files={"file": ("demo.png", data, "image/png")})
        if response.status_code != 200:
            raise SystemExit(f"API failure {response.status_code}: {response.text[:300]}")
        rows = response.json()
        if [row["model"] for row in rows] != names:
            raise SystemExit("Model order or count mismatch")
        for name, row in zip(names, rows):
            direct = loader.create_analyzer(model_name=name, device="cpu").predict(image.copy())
            if direct["status"] != "success" or row["status"] != "success":
                raise SystemExit(f"{name}: demo requires review")
            for metric in ("vertical_cdr", "horizontal_cdr", "area_ratio"):
                if not math.isclose(row[metric], direct[metric], abs_tol=1e-6, rel_tol=0):
                    raise SystemExit(f"{name}: mismatch for {metric}")
            print(f"{name}: PASS | vertical CDR {row['vertical_cdr']:.4f}")
    print("PASS: 4 models, 12 measurements matched direct inference.")


if __name__ == "__main__":
    asyncio.run(check())
