# CSaransh2

This Three.js viewer displays the JSON exported by [SAVI](../README.md). To create a first example, follow [Try a synthetic loop](../README.md#try-a-synthetic-loop).

From this directory, use Node.js 22.12 or later with npm.

```sh
npm ci
npm run dev
```

Open the local address printed by Vite. Choose **Open a cascade JSON file** and select `savi_toolkit/savi_output/loop.json` or your own SAVI export. Use the folder button to open a split export containing `manifest.json` and the frame files. Drag to rotate and scroll to zoom.

Run `npm test` for the viewer tests, or `npm run build` to type-check and build the static viewer in `dist/`. Use `npm run preview` to serve the build locally.
