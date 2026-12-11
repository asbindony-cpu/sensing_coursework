"""config.py - Load and save the JSON configuration files.

Two files live in the config/ folder:
    settings.json  - camera, filter, controller, serial and simulator parameters
    objects.json   - one detection profile per object (A, B, C)

Keeping the numbers in JSON (not in the code) means you can tune them from the
UI, press 's' to save, and the next run starts with the tuned values.
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(ROOT, "config")
SETTINGS_PATH = os.path.join(CONFIG_DIR, "settings.json")
OBJECTS_PATH = os.path.join(CONFIG_DIR, "objects.json")


def load_json(path):
    """Read a JSON file and return it as a dict."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, data):
    """Write a dict to a JSON file with readable indentation."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_settings(path=SETTINGS_PATH):
    return load_json(path)


def load_objects(path=OBJECTS_PATH):
    return load_json(path)


def resolve_path(p):
    """Turn a path relative to the project root into an absolute path."""
    return p if os.path.isabs(p) else os.path.join(ROOT, p)
