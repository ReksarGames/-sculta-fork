export type WasmSource =
  | WebAssembly.Module
  | WebAssembly.Instance
  | SchnappsEngine
  | ArrayBuffer
  | ArrayBufferView
  | Response
  | URL
  | string
  | Promise<
      | WebAssembly.Module
      | WebAssembly.Instance
      | SchnappsEngine
      | ArrayBuffer
      | ArrayBufferView
      | Response
      | URL
      | string
    >;

export type SchnappsDialect = "pipe" | "schnapps-pipe" | "a" | "default" | "compact" | "dsl" | "schnapps-dsl" | "b";
export type SchnappsUnit = "m" | "cm" | "mm" | "um" | "in" | "ft";
export type SchnappsExportFormat = "glb" | "step" | "stp" | "3mf" | "stl" | "obj" | "svg" | "png";
export type SchnappsView = "quad" | "front" | "back" | "right" | "left" | "top" | "iso";
export type SchnappsRenderView = SchnappsView;

export interface SchnappsSyncStatus {
  rev: number;
  stale_render: boolean;
  stale_export: boolean;
  parts: number;
  last_part: string | null;
  text: string;
  consumed_helpers?: string[];
}

export interface SchnappsLintFinding {
  severity: "warn" | "info";
  code: string;
  part: string;
  message: string;
}

export interface SchnappsPartContact {
  a: string;
  b: string;
  kind: "Intersecting" | "FlushContact" | "NearGap" | "Disjoint";
  min_distance: number;
}

export interface SchnappsLintReport {
  clean: boolean;
  findings: SchnappsLintFinding[];
  contacts: SchnappsPartContact[];
  text: string;
  critique: string | null;
}

export interface SchnappsInvariants {
  verts: number;
  edges: number;
  faces: number;
  tris: number;
  watertight: boolean;
  non_manifold_edges: number;
  boundary_edges: number;
  euler: number;
  genus: number;
  consistent_winding: boolean;
  degenerate_faces: number;
  nan_verts: number;
  components: number;
  signed_volume: number;
  volume: number;
  surface_area: number;
  bbox_min: [number, number, number];
  bbox_max: [number, number, number];
  size: [number, number, number];
  tags: Record<string, number>;
}

export interface SchnappsPlanarRegion {
  orientation: string;
  normal: [number, number, number];
  offset: number;
  area: number;
  centroid: [number, number, number];
  bbox_min: [number, number, number];
  bbox_max: [number, number, number];
  span: [number, number, number];
  face_count: number;
}

export interface SchnappsCylindricalFeature {
  kind: "bore" | "boss" | string;
  axis_label: string;
  axis: [number, number, number];
  center: [number, number, number];
  radius: number;
  diameter: number;
  height: number;
  arc_deg: number;
  face_count: number;
}

export interface SchnappsWallThickness {
  min: number;
  median: number;
  samples: number;
}

export interface SchnappsMeshFeatures {
  bbox_min: [number, number, number];
  bbox_max: [number, number, number];
  size: [number, number, number];
  center: [number, number, number];
  surface_area: number;
  symmetry: [boolean, boolean, boolean];
  wall_thickness: SchnappsWallThickness | null;
  planes: SchnappsPlanarRegion[];
  cylinders: SchnappsCylindricalFeature[];
}

export interface SchnappsFeaturesResult {
  part: string;
  unit: SchnappsUnit | string;
  text: string;
  features: SchnappsMeshFeatures;
}

export interface SchnappsObservation {
  ok: boolean;
  /** A shifted Boolean was accepted in the current scene history. Undo and rollback restore this flag. */
  boolean_approximate: boolean;
  elapsed_ms: number;
  parts: Record<string, SchnappsInvariants>;
  diff: string;
  warnings: string[];
  text: string;
}

export interface LoadSchnappsOptions {
  /** Create a fresh WebAssembly.Instance instead of reusing the cached engine. */
  fresh?: boolean;
}

export interface SessionEvalOptions {
  /** Modeling notation: `"pipe"` (default) or `"compact"`. */
  dialect?: SchnappsDialect;
  /** Roll back on strict manifold/invariant checks or known Boolean perturbation (default `true`). */
  strict?: boolean;
  /** Model unit (`m|cm|mm|um|in|ft`; defaults to current scene unit / `"m"`). */
  unit?: SchnappsUnit | string;
}

export interface EvalOptions extends SessionEvalOptions {
  /** Optional WASM module/bytes/Response/URL for edge & browser runtimes. */
  wasm?: WasmSource;
}

export interface ExportOptions extends EvalOptions {
  /** Named part to export (defaults to the last assigned part). Cannot be combined with scene: true. */
  part?: string;
  /** Export all named scene parts. Omit `part` when this is true. */
  scene?: boolean;
  /** Render resolution in pixels for PNG exports (default `512`). */
  size?: number;
  /** Camera view for PNG renders (`quad|front|back|right|left|top|iso`, default `"quad"`). */
  view?: SchnappsRenderView | string;
  /** Diagnostic render mode for PNG renders (`shaded|section|wire|scale`, default `"shaded"`). */
  mode?: "shaded" | "section" | "wire" | "scale" | string;
}

export interface EngineSpecOptions {
  dialect?: SchnappsDialect;
  gbnf?: boolean;
}

export interface SpecOptions extends EngineSpecOptions {
  /** Optional WASM module/bytes/Response/URL for edge & browser runtimes. */
  wasm?: WasmSource;
}

export interface TopicOptions {
  /** Optional WASM module/bytes/Response/URL for edge & browser runtimes. */
  wasm?: WasmSource;
}

/** Stateful transactional modeling session backed by the WASM engine. */
export class SchnappsSession {
  /** Set the session model unit (`m`, `cm`, `mm`, `um`, `in`, `ft`). */
  setUnit(unit: SchnappsUnit | string): string;
  /** Attach an in-memory binary asset (`.glb`, `.obj`, `.stl`) for `load("name")` calls in WASM. */
  insertAsset(name: string, bytes: Uint8Array): string;
  /** Evaluate a modeling script transactionally and return invariants + diff. */
  eval(code: string, opts?: SessionEvalOptions): SchnappsObservation;
  /** Inspect current scene invariants without mutating state. */
  inspect(): SchnappsObservation;
  /** Inspect a single named part's invariants, tags, and sync status. */
  inspectPart(part: string): string;
  /** Return revision & render/export staleness status. */
  syncStatus(): SchnappsSyncStatus;
  /** Run deterministic Layer A geometric craftsmanship lint & assembly contact graph. */
  lint(opts?: { includeRawBox?: boolean; profile?: "general" | "mechanical" | "print" }): SchnappsLintReport;
  /** Copy-on-write snapshot control: `checkpoint`, `rollback`, `undo`, or `reset`. */
  tx(action: "checkpoint" | "rollback" | "undo" | "reset", tag?: string): string;
  /** Export a part to `.glb`, `.step`, `.3mf`, `.stl`, `.obj`, `.svg`, or `.png` bytes. */
  exportBytes(format: SchnappsExportFormat, opts?: { part?: string; size?: number; view?: SchnappsRenderView | string }): Uint8Array;
  /** Export all named scene parts as bytes (`.glb` default; also `.obj`, `.3mf`, `.stl`, `.step`, `.svg`, `.png`). */
  exportSceneBytes(format?: SchnappsExportFormat): Uint8Array;
  /** Render a studio PNG preview (`quad|front|back|right|left|top|iso`) of all named scene parts combined. */
  exportScenePngBytes(size?: number, view?: SchnappsView | string): Uint8Array;
  /** Render a named view (`quad|front|back|right|left|top|iso`) PNG for a part or the full scene. */
  exportViewPngBytes(opts?: {
    part?: string;
    size?: number;
    view?: SchnappsView | string;
    scene?: boolean;
    markRendered?: boolean;
    /** Write RGBA pixels on a transparent background. Defaults to false. */
    transparent?: boolean;
    /** Draw view names and quad dividers. Defaults to true. */
    labels?: boolean;
    /** Diagnostic render mode (`shaded|section|wire|scale`). Defaults to `"shaded"`. */
    mode?: "shaded" | "section" | "wire" | "scale" | string;
  }): Uint8Array;
  /** Record that the current scene revision has been visually rendered (e.g. after writing a PNG). */
  markRendered(): void;
  /** Render a 1200x900 dimensioned SVG blueprint of all named scene parts combined. */
  exportSceneSvg(): string;
  /** Compute topological & spatial invariants for the current or named part. */
  invariants(part?: string): SchnappsInvariants;
  /** Compile (lazily cached) geometric features (planes, bores/bosses, symmetry, wall thickness). */
  features(part?: string): SchnappsFeaturesResult;
  /** Release this session's memory from the WASM heap. */
  free(): void;
}

/** Loaded Schnapps WebAssembly engine instance. */
export class SchnappsEngine {
  constructor(instance: WebAssembly.Instance);
  /** Return the compact language reference or formal GBNF grammar. */
  spec(opts?: EngineSpecOptions): string;
  /** Return an on-demand domain spec (`deform|curves|uv|remesh|scene`). */
  specTopic(topic: string): string;
  /** Create a new stateful modeling session. */
  createSession(): SchnappsSession;
}

/** Load and instantiate the Schnapps WASM engine (cached by default). */
export function loadSchnapps(wasmSource?: WasmSource, opts?: LoadSchnappsOptions): Promise<SchnappsEngine>;
/** One-shot helper: evaluate a script and return the parsed Observation. */
export function evalPipe(code: string, opts?: EvalOptions): Promise<SchnappsObservation>;
/** Exports bytes only if no known Boolean shift occurred. Use a session to review approximations. */
export function exportMesh(
  code: string,
  format?: SchnappsExportFormat,
  opts?: ExportOptions
): Promise<Uint8Array>;
/** One-shot helper: evaluate a script and render a 4-view studio PNG. */
export function renderPng(code: string, size?: number, opts?: ExportOptions): Promise<Uint8Array>;
/** One-shot helper: evaluate a script and render a 1200x900 dimensioned SVG blueprint string. */
export function drawSvg(code: string, opts?: ExportOptions): Promise<string>;
/** Return the compact language reference or formal GBNF grammar. */
export function getSpec(opts?: SpecOptions): Promise<string>;
/** Return an on-demand domain spec (`deform|curves|uv|remesh|scene`). */
export function getSpecTopic(topic: string, opts?: TopicOptions): Promise<string>;
