
from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DASHBOARD_PATH = (
    ROOT
    / "monitoring"
    / "grafana"
    / "dashboards"
    / "ppe-monitoring.json"
)

EXPECTED_UID = "ppe-api-monitoring"
DATASOURCE = {
    "type": "prometheus",
    "uid": "prometheus",
}


def build_panels() -> list[dict]:
    """Create the three PPE drift monitoring panels."""

    overall_drift = {
        "id": 10,
        "title": "Overall data drift (PSI)",
        "description": (
            "Share of monitored features exceeding the PSI threshold. "
            "The Prometheus drift alert triggers at 50%."
        ),
        "type": "stat",
        "gridPos": {
            "h": 6,
            "w": 6,
            "x": 0,
            "y": 32,
        },
        "datasource": DATASOURCE,
        "targets": [
            {
                "expr": (
                    'ppe_data_drift_share{job="ppe_data_drift"}'
                ),
                "refId": "A",
                "legendFormat": "Drifted features",
                "instant": True,
            }
        ],
        "fieldConfig": {
            "defaults": {
                "unit": "percentunit",
                "min": 0,
                "max": 1,
                "thresholds": {
                    "mode": "absolute",
                    "steps": [
                        {
                            "color": "green",
                            "value": None,
                        },
                        {
                            "color": "yellow",
                            "value": 0.3,
                        },
                        {
                            "color": "red",
                            "value": 0.5,
                        },
                    ],
                },
            },
            "overrides": [],
        },
        "options": {
            "reduceOptions": {
                "calcs": ["lastNotNull"],
                "fields": "",
                "values": False,
            },
            "orientation": "auto",
            "colorMode": "background",
            "graphMode": "none",
            "textMode": "value_and_name",
            "wideLayout": True,
            "justifyMode": "center",
        },
    }

    feature_drift = {
        "id": 11,
        "title": "Feature drift scores (PSI)",
        "description": (
            "Population Stability Index for every monitored feature. "
            "Scores at or above 0.10 exceed the configured threshold."
        ),
        "type": "timeseries",
        "gridPos": {
            "h": 10,
            "w": 12,
            "x": 6,
            "y": 32,
        },
        "datasource": DATASOURCE,
        "targets": [
            {
                "expr": (
                    'ppe_data_drift_feature_score'
                    '{job="ppe_data_drift"}'
                ),
                "refId": "A",
                "legendFormat": "{{feature}}",
            }
        ],
        "fieldConfig": {
            "defaults": {
                "unit": "none",
                "min": 0,
                "thresholds": {
                    "mode": "absolute",
                    "steps": [
                        {
                            "color": "green",
                            "value": None,
                        },
                        {
                            "color": "red",
                            "value": 0.1,
                        },
                    ],
                },
            },
            "overrides": [],
        },
        "options": {
            "legend": {
                "displayMode": "list",
                "placement": "bottom",
            },
            "tooltip": {
                "mode": "multi",
                "sort": "desc",
            },
        },
    }

    dataset_size = {
        "id": 12,
        "title": "Monitoring dataset sizes",
        "description": (
            "Number of reference observations compared with "
            "current monitoring observations."
        ),
        "type": "stat",
        "gridPos": {
            "h": 6,
            "w": 6,
            "x": 18,
            "y": 32,
        },
        "datasource": DATASOURCE,
        "targets": [
            {
                "expr": (
                    'ppe_data_drift_reference_samples'
                    '{job="ppe_data_drift"}'
                ),
                "refId": "A",
                "legendFormat": "Reference",
                "instant": True,
            },
            {
                "expr": (
                    'ppe_data_drift_current_samples'
                    '{job="ppe_data_drift"}'
                ),
                "refId": "B",
                "legendFormat": "Current",
                "instant": True,
            },
        ],
        "fieldConfig": {
            "defaults": {
                "unit": "short",
                "min": 0,
            },
            "overrides": [],
        },
        "options": {
            "reduceOptions": {
                "calcs": ["lastNotNull"],
                "fields": "",
                "values": False,
            },
            "orientation": "horizontal",
            "colorMode": "value",
            "graphMode": "none",
            "textMode": "value_and_name",
            "wideLayout": True,
            "justifyMode": "center",
        },
    }

    return [
        overall_drift,
        feature_drift,
        dataset_size,
    ]


def update_dashboard() -> None:
    if not DASHBOARD_PATH.is_file():
        raise FileNotFoundError(
            f"Dashboard not found: {DASHBOARD_PATH}"
        )

    with DASHBOARD_PATH.open("r", encoding="utf-8") as file:
        dashboard = json.load(file)

    if dashboard.get("uid") != EXPECTED_UID:
        raise ValueError(
            "Unexpected dashboard UID: "
            f"{dashboard.get('uid')}"
        )

    panels = dashboard.get("panels")

    if not isinstance(panels, list):
        raise ValueError("Dashboard panels must be a list.")

    # Reject duplicate IDs before making any modification.
    existing_ids = [panel.get("id") for panel in panels]

    if len(existing_ids) != len(set(existing_ids)):
        raise ValueError("Dashboard contains duplicate panel IDs.")

    # Verify that all original panels are still present.
    original_ids = set(range(1, 10))

    if not original_ids.issubset(set(existing_ids)):
        raise ValueError(
            "One or more original panels (IDs 1-9) are missing. "
            "Dashboard was not modified."
        )

    new_panels = build_panels()

    for new_panel in new_panels:
        panel_id = new_panel["id"]
        panel_title = new_panel["title"]

        # Do not overwrite an unrelated panel.
        for existing in panels:
            if (
                existing.get("title") == panel_title
                and existing.get("id") != panel_id
            ):
                raise ValueError(
                    f"Panel title already exists under another ID: "
                    f"{panel_title}"
                )

        matching = [
            panel
            for panel in panels
            if panel.get("id") == panel_id
        ]

        if matching:
            if matching[0].get("title") != panel_title:
                raise ValueError(
                    f"Panel ID {panel_id} is already used by "
                    f"'{matching[0].get('title')}'. "
                    "Dashboard was not modified."
                )

            # Update our own panel if the script is run again.
            matching_index = panels.index(matching[0])
            panels[matching_index] = new_panel

        else:
            panels.append(new_panel)

    # Confirm exactly three additional panels exist.
    final_ids = [panel.get("id") for panel in panels]

    if len(final_ids) != len(set(final_ids)):
        raise ValueError("Duplicate panel IDs after update.")

    expected_new_ids = {10, 11, 12}

    if not expected_new_ids.issubset(set(final_ids)):
        raise ValueError("Not all drift panels were added.")

    dashboard["panels"] = panels

    # Validate serialized JSON before writing it.
    serialized = json.dumps(
        dashboard,
        indent=2,
        ensure_ascii=False,
    ) + "\n"

    json.loads(serialized)

    original_content = DASHBOARD_PATH.read_text(
        encoding="utf-8"
    )

    if original_content == serialized:
        print("Dashboard is already up to date.")
        return

    # Preserve a timestamped backup.
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    backup_path = DASHBOARD_PATH.with_name(
        f"ppe-monitoring.json.bak-{timestamp}"
    )

    shutil.copy2(DASHBOARD_PATH, backup_path)

    # Write atomically to avoid a partially written dashboard.
    temporary_path = DASHBOARD_PATH.with_name(
        DASHBOARD_PATH.name + ".tmp"
    )

    try:
        temporary_path.write_text(
            serialized,
            encoding="utf-8",
        )
        temporary_path.replace(DASHBOARD_PATH)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    print("Grafana dashboard updated successfully.")
    print(f"Backup: {backup_path}")
    print(f"Dashboard: {DASHBOARD_PATH}")
    print(f"Total panels: {len(panels)}")

    print("\nPanel inventory:")

    for panel in sorted(
        panels,
        key=lambda item: item.get("id", 0),
    ):
        print(
            f"ID {panel['id']}: "
            f"{panel.get('title')} "
            f"({panel.get('type')})"
        )


def main() -> int:
    try:
        update_dashboard()
        return 0

    except (
        OSError,
        ValueError,
        TypeError,
        json.JSONDecodeError,
    ) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
