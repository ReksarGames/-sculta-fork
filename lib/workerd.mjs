/**
 * schnapps-3d/workerd — Zero-boilerplate Cloudflare Workers entrypoint.
 *
 * Selected automatically via the `workerd` export condition in package.json.
 * Statically imports `../wasm/schnapps.wasm` (matching Wrangler's default `.wasm`
 * CompiledWasm bundling rule) so `evalPipe`, `exportMesh`, `renderPng`,
 * `drawSvg`, `getSpec`, and `loadSchnapps()` work with zero setup.
 */

import schnappsWasm from "../wasm/schnapps.wasm";
import { _setDefaultWasmModule } from "./edge.mjs";

_setDefaultWasmModule(schnappsWasm);

export {
  SchnappsEngine,
  SchnappsSession,
  loadSchnapps,
  evalPipe,
  exportMesh,
  renderPng,
  drawSvg,
  getSpec,
  getSpecTopic,
} from "./edge.mjs";
