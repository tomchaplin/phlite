<script lang="ts">
  import { untrack } from 'svelte';
  import SourceTabs, { type Source } from '../../components/SourceTabs.svelte';
  import FileDrop from '../../components/FileDrop.svelte';
  import Options from '../../components/Options.svelte';
  import Segmented from '../../components/Segmented.svelte';
  import More from '../../components/More.svelte';
  import ComputeRow from '../../components/ComputeRow.svelte';
  import Results from '../../components/Results.svelte';
  import FiltrationSlider from '../../components/FiltrationSlider.svelte';
  import ImageView, { type Tool } from './ImageView.svelte';
  import EditBar from '../../components/EditBar.svelte';
  import { History } from '../../lib/history.svelte';
  import { Runner } from '../../lib/runner.svelte';
  import { IMAGE, defaultsFor } from '../../lib/options';
  import { randomSeed } from '../../lib/random';
  import type { BinaryFiltration, Job } from '../../lib/types';
  import { EXAMPLES, smoothNoise, loadImage, blur, type Img } from './data';

  /** Persistence of an image, or (on the videos' side of the tab) the zigzag of a video: shared with the other side. */
  let { kind = $bindable() }: { kind: 'persistence' | 'zigzag' } = $props();
  let source = $state<Source>('examples');
  let exampleId = $state(EXAMPLES[0].id);
  let img = $state.raw<Img>(EXAMPLES[0].make());
  let superlevel = $state(EXAMPLES[0].superlevel);
  let construction = $state<'T' | 'V'>('T');
  /** Wrap both axes round, as GUDHI's PeriodicCubicalComplex (a torus). */
  let periodic = $state(false);
  /** A filtration of the binary image (pixels above 0.5), as giotto-tda's, or none: the image itself. */
  let binary = $state<BinaryFiltration | null>(null);
  let options = $state(defaultsFor(IMAGE));
  const runner = new Runner();

  // ---- The image, with undo ----
  const history = new History<Img>(40);
  function replace(next: Img) {
    history.commit(img);
    img = next;
  }
  function undo() {
    const previous = history.undo(img);
    if (previous) img = previous;
  }
  function redo() {
    const next = history.redo(img);
    if (next) img = next;
  }

  function useExample(id: string) {
    const ex = EXAMPLES.find((e) => e.id === id)!;
    exampleId = id;
    replace(ex.make());
    superlevel = ex.superlevel;
  }

  let noiseSize = $state(64);
  let noiseScale = $state(16);
  let noiseSeed = $state(1);
  function useNoise(newSeed = false) {
    if (newSeed) noiseSeed = randomSeed();
    replace(smoothNoise(noiseSize, noiseScale, noiseSeed));
  }

  let maxSide = $state(96);
  let uploadError = $state<string | null>(null);
  let lastFile: File | null = null;
  async function upload(file: File | null) {
    if (!file) return;
    lastFile = file;
    try {
      replace(await loadImage(file, maxSide));
      uploadError = null;
    } catch (e) {
      uploadError = `Couldn't read that image: ${(e as Error).message}`;
    }
  }

  // ---- Editing ----
  let tool = $state<Tool | null>(null);
  let brush = $state(4);
  let paintValue = $state(1);
  let canvasSize = $state(64);
  const TOOLS: [Tool, string, string][] = [
    ['paint', 'Paint', 'Paint the chosen value with a soft round brush'],
    ['smooth', 'Smooth', 'Blur the image under the brush'],
    ['pick', 'Pick', "Click a pixel to paint with its value"],
  ];
  function blank(fill: number) {
    replace({ width: canvasSize, height: canvasSize, pixels: new Float64Array(canvasSize * canvasSize).fill(fill) });
    tool = 'paint';
    paintValue = 1 - fill;
  }
  const invert = () => replace({ ...img, pixels: img.pixels.map((v) => 1 - v) });

  // ---- Computing ----
  const job = $derived<Job>({
    pipeline: 'image',
    pixels: img.pixels,
    width: img.width,
    height: img.height,
    superlevel,
    construction,
    periodic,
    binary,
    options: $state.snapshot(options),
  });
  $effect(() => {
    const j = job;
    if (runner.auto) untrack(() => runner.schedule(j));
  });

  const range = $derived.by(() => {
    let lo = Infinity;
    let hi = -Infinity;
    for (const v of img.pixels) {
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    }
    return lo === hi ? ([lo, lo + 1] as [number, number]) : ([lo, hi] as [number, number]);
  });
  const domain = $derived<[number, number]>([range[0], range[1] + (range[1] - range[0]) * 0.04]);
  const bar = $derived(runner.selected === null ? null : (runner.result?.barcode.bars[runner.selected] ?? null));
  const describe = (c: number[]) => {
    const [X, Y] = c;
    const p = (a: number) => a / 2;
    if (X % 2 === 0 && Y % 2 === 0) return `pixel (${p(X)}, ${p(Y)})`;
    if (X % 2 === 1 && Y % 2 === 1) return `square (${p(X - 1)}–${p(X + 1)}, ${p(Y - 1)}–${p(Y + 1)})`;
    return X % 2 === 1 ? `edge (${p(X - 1)}–${p(X + 1)}, ${p(Y)})` : `edge (${p(X)}, ${p(Y - 1)}–${p(Y + 1)})`;
  };
</script>

<div class="layout">
  <div>
    <div class="panel">
      <ImageView
        {img}
        t={runner.t}
        {superlevel}
        {construction}
        {bar}
        {tool}
        {brush}
        value={paintValue}
        onstart={() => history.begin(img)}
        onpaint={(i) => {
          history.edited();
          img = i;
        }}
        onpick={(v) => {
          paintValue = Math.round(Math.min(1, Math.max(0, v)) * 100) / 100;
          tool = 'paint';
        }}
      />
      <div style="margin-top: 0.6rem">
        <FiltrationSlider bind:t={runner.t} {domain} reversed={superlevel} label="Intensity" />
      </div>
      <div class="legend" style="margin-top: 0.4rem">
        <span>{img.width}×{img.height} pixels</span>
        <span><i style="background: var(--dim0)"></i>the {superlevel ? 'superlevel' : 'sublevel'} set at the slider's value</span>
        {#if bar}<span>coloured: the representative · red dashes: the cell that kills it</span>{/if}
      </div>
      <EditBar
        bind:tool
        tools={TOOLS}
        canUndo={history.past.length > 0}
        canRedo={history.future.length > 0}
        onundo={undo}
        onredo={redo}
      >
        {#if tool === 'paint' || tool === 'smooth'}
          <label class="field"><span>Brush</span><input type="range" min="0.5" max="16" step="0.5" bind:value={brush} /><span>{brush}px</span></label>
        {/if}
        {#if tool === 'paint'}
          <label class="field"><span>Value</span><input type="range" min="0" max="1" step="0.05" bind:value={paintValue} />
            <span class="swatch" style="background: rgb({paintValue * 255},{paintValue * 255},{paintValue * 255})"></span></label>
        {/if}
        <button onclick={() => replace(blur(img))}>Blur all</button>
        <button onclick={invert}>Invert</button>
      </EditBar>
    </div>

    <div class="panel secondary">
      <h3>Image</h3>
      <SourceTabs bind:source drawLabel="New" />
      {#if source === 'examples'}
        <div class="chips">
          {#each EXAMPLES as ex}
            <button class:on={exampleId === ex.id} onclick={() => useExample(ex.id)}>{ex.name}</button>
          {/each}
        </div>
        <p class="note">{EXAMPLES.find((e) => e.id === exampleId)?.about}</p>
      {:else if source === 'random'}
        <label class="field"><span>Size</span><input type="range" min="16" max="192" step="8" bind:value={noiseSize} onchange={() => useNoise()} /><span>{noiseSize}²</span></label>
        <label class="field"><span>Feature size</span><input type="range" min="3" max="48" bind:value={noiseScale} onchange={() => useNoise()} /><span>{noiseScale}px</span></label>
        <div class="field"><span>Seed {noiseSeed}</span><button onclick={() => useNoise(true)}>New terrain</button></div>
      {:else if source === 'upload'}
        <FileDrop accept="image/*" onfile={upload}>Any image your browser can open. It is turned to greyscale (brightness) and scaled down.</FileDrop>
        <label class="field"><span>Longest side</span>
          <select bind:value={maxSide} onchange={() => upload(lastFile)}>
            {#each [32, 64, 96, 128, 192, 256] as s}<option value={s}>{s} pixels</option>{/each}
          </select>
        </label>
        {#if uploadError}<p class="error">{uploadError}</p>{/if}
      {:else}
        <div class="tools">
          <button onclick={() => blank(0)}>New black</button>
          <button onclick={() => blank(1)}>New white</button>
          <select bind:value={canvasSize}>
            {#each [32, 48, 64, 96, 128] as s}<option value={s}>{s}×{s}</option>{/each}
          </select>
        </div>
        <p class="note">
          A blank canvas to paint on with the editing tools under the image. Any image (an example, random terrain or
          your own) can be painted on the same way.
        </p>
      {/if}
    </div>
  </div>

  <div>
    <div class="panel">
      <Results
        result={runner.result}
        error={runner.error}
        running={runner.running}
        {domain}
        reversed={superlevel}
        bind:selected={runner.selected}
        bind:t={runner.t}
        {describe}
        name="image"
        badge="Barcode · 𝔽2"
      />
    </div>

    <div class="panel secondary">
      <h3>Compute</h3>
      <div class="field"><span>Compute</span>
        <Segmented
          label="What to compute"
          bind:value={kind}
          options={[
            { id: 'persistence', label: 'Persistence', title: "The persistent homology of the image's sublevel (or superlevel) sets" },
            { id: 'zigzag', label: 'Zigzag (video)', title: "Zigzag persistence of a video's frames, each cut at a threshold" },
          ]}
        />
      </div>
      <div class="field"><span>Order</span>
        <Segmented
          label="Order"
          value={superlevel ? 'super' : 'sub'}
          options={[
            { id: 'sub', label: 'Dark first', title: 'Sublevel sets' },
            { id: 'super', label: 'Bright first', title: 'Superlevel sets' },
          ]}
          onchange={(v) => (superlevel = v === 'super')}
        />
      </div>
      <div class="field"><span>Construction</span>
        <Segmented
          label="Construction"
          bind:value={construction}
          options={[
            { id: 'T', label: 'T: pixels as squares', title: 'Pixels touching at a corner are connected' },
            { id: 'V', label: 'V: pixels as vertices', title: 'Only pixels sharing a side are connected' },
          ]}
        />
      </div>
      <More>
        {#snippet lead()}{construction === 'T' ? 'Pixels touching at a corner are connected.' : 'Only pixels sharing a side are connected.'}{/snippet}
        {#if construction === 'T'}
          The cubical complex with a square per pixel, entering at the pixel's value, and every edge and vertex entering
          with the {superlevel ? 'brightest' : 'darkest'} square around it.
        {:else}
          The cubical complex with a vertex per pixel, an edge between neighbouring pixels and a square for each 2×2 block;
          each cell enters with the {superlevel ? 'darkest' : 'brightest'} of its pixels.
        {/if}
        Computed by <code>phlite_images</code>' cubical complexes, nothing stored but the image.
      </More>
      <label class="field"><span>Values</span>
        <select bind:value={binary}>
          <option value={null}>the pixel values</option>
          <option value="height">binary: height (along the diagonal)</option>
          <option value="radial">binary: radial (from the centre)</option>
          <option value="dilation">binary: dilation</option>
          <option value="erosion">binary: erosion</option>
          <option value="signed_distance">binary: signed distance</option>
          <option value="density">binary: density (radius 3)</option>
        </select>
      </label>
      {#if binary}
        <More>
          {#snippet lead()}The image made binary (pixels above 0.5), then filtered.{/snippet}
          As giotto-tda's <code>gtda.images</code> filtrations (<code>phlite.images.filtrations</code>): pixels unreached
          by the filtration enter last. The view still shows the image itself.
        </More>
      {/if}
      <label class="field"><span>Periodic</span>
        <input type="checkbox" bind:checked={periodic} />
        <span class="note">wrap round (a torus)</span>
      </label>
      {#if periodic}
        <More>
          {#snippet lead()}Features crossing an edge join up; a constant image has two loops and a void.{/snippet}
          As <code>cubical(image, periodic=True)</code> and GUDHI's <code>PeriodicCubicalComplex</code>. Built explicitly,
          without representatives.
        </More>
      {/if}
      <Options bind:options defaults={IMAGE} />
      <ComputeRow {runner} {job} />
    </div>
  </div>
</div>

<style>
  .swatch { width: 1.4rem; height: 1.1rem; border: 1px solid var(--line); border-radius: 3px; }
</style>
