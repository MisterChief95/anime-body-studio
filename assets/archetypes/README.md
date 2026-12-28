# Archetypes

Place versioned, Blender-authored `.arch` base mesh bundles under:

```text
assets/archetypes/<id>/<version>/
├── archetype.arch.json
└── archetype.arch.bin
```

Export from Blender using [`tools/blender/export_archetype.py`](../../tools/blender/export_archetype.py).

Released archetype versions are immutable — never overwrite an existing version folder.

To test the app right now, drag and drop any `.arch.json` + `.arch.bin` pair onto the viewport or click **Load .arch** in the top bar.
