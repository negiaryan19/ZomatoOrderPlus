"""Validate merged staging settings using disposable example values, without printing secrets."""

import json
import os
import subprocess

from orderpulse.config import Settings


def main() -> None:
    env = {
        **os.environ,
        "POSTGRES_USER": "compose_test",
        "POSTGRES_PASSWORD": "compose-test-only",
        "POSTGRES_DB": "compose_test",
        "REDIS_PASSWORD": "compose-test-only",
        "API_AUTH_TOKEN": "compose-test-only",
        "TRUSTED_API_BASE": "http://127.0.0.1:8000",
    }
    result = subprocess.run(
        [
            "docker",
            "compose",
            "-f",
            "docker-compose.yml",
            "-f",
            "deploy/docker-compose.staging.yml",
            "config",
            "--format",
            "json",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    services = json.loads(result.stdout)["services"]
    ports = services["orderpulse-api"]["ports"]
    assert len(ports) == 1 and ports[0]["host_ip"] == "127.0.0.1"
    for name in ("orderpulse-api", "orderpulse-migrate", "orderpulse-outbox", "orderpulse-worker"):
        settings = Settings(
            **{key.lower(): value for key, value in services[name]["environment"].items()}
        )
        assert settings.app_env == "production"
        assert settings.api_auth_token == "compose-test-only"
    print("Staging: four production settings validated; API publishes only on loopback.")


if __name__ == "__main__":
    main()
