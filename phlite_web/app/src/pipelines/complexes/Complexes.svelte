<script lang="ts">
  import SpectralTable from './SpectralTable.svelte';
  import { untrack } from 'svelte';
  import SourceTabs, { type Source } from '../../components/SourceTabs.svelte';
  import FileDrop from '../../components/FileDrop.svelte';
  import Options from '../../components/Options.svelte';
  import ComputeRow from '../../components/ComputeRow.svelte';
  import Results from '../../components/Results.svelte';
  import FiltrationSlider from '../../components/FiltrationSlider.svelte';
  import ComplexView, { type Tool } from './ComplexView.svelte';
  import Segmented from '../../components/Segmented.svelte';
  import More from '../../components/More.svelte';
  import { JOINS } from '../../lib/joins';
  import MatrixView from './MatrixView.svelte';
  import { Runner } from '../../lib/runner.svelte';
  import { COMPLEX, defaultsFor } from '../../lib/options';
  import { barDomain } from '../../lib/scale';
  import { randomSeed } from '../../lib/random';
  import type { Job } from '../../lib/types';
  import { EXAMPLES, FORMAT_HELP, randomComplex, toText, parseText, effectiveValues, drawable, vertexSets, lifetimesOf, parseLifetimes, formatLifetimes, type Complex } from './data';

  let source = $state<Source>('examples');
  let exampleId = $state(EXAMPLES[0].id);
  let c = $state.raw<Complex>(EXAMPLES[0].make());
  let modulus = $state(2);
  let maxDim = $state<number | null>(null);
  /** Ordinary persistence of the filtration; extended (up through it, then back down); or a zigzag of the cells'
   * lifetimes. */
  let kind = $state<'ordinary' | 'extended' | 'zigzag'>(EXAMPLES[0].zigzag ? 'zigzag' : 'ordinary');
  const extended = $derived(kind === 'extended');
  const zigzag = $derived(kind === 'zigzag');
  let intersection = $state(false);
  let options = $state(defaultsFor(COMPLEX));
  const runner = new Runner();

  function useExample(id: string) {
    const ex = EXAMPLES.find((e) => e.id === id)!;
    exampleId = id;
    c = ex.make();
    modulus = ex.modulus;
    kind = ex.zigzag ? 'zigzag' : kind === 'zigzag' ? 'ordinary' : kind;
  }

  let randomN = $state(30);
  let randomRadius = $state(0.3);
  let randomValues = $state<'rips' | 'height'>('rips');
  let seed = $state(1);
  function useRandom(newSeed = false) {
    if (newSeed) seed = randomSeed();
    c = randomComplex(randomN, randomRadius, randomValues, seed);
    // Without 3-cells, every tetrahedron's four triangles would make a spurious H₂ class
    maxDim = 1;
  }

  let uploadError = $state<string | null>(null);
  async function upload(file: File) {
    try {
      c = parseText(await file.text());
      uploadError = null;
    } catch (e) {
      uploadError = (e as Error).message;
    }
  }

  // ---- Building: by drawing, or by editing the text ----
  let mode = $state<'draw' | 'text'>('draw');
  let tool = $state<Tool>('vertex');
  let valuesBy = $state<'order' | 'length' | 'height' | 'text'>('order');
  let text = $state('');
  let textError = $state<string | null>(null);
  function startBuilding() {
    if (!drawable(c)) c = [];
    text = toText(c);
  }
  $effect(() => {
    if (source === 'draw') untrack(startBuilding);
  });
  function assignValues(cells: Complex): Complex {
    if (valuesBy === 'text') return cells;
    const verts = vertexSets(cells);
    return cells.map((x, i) => {
      let value: number | null = null;
      if (valuesBy === 'order') value = i;
      else if (valuesBy === 'height') value = x.dim === 0 && x.pos ? Math.round(100 * x.pos[1]) / 100 : null;
      else if (x.dim > 0) {
        let m = 0;
        for (const a of verts[i]) for (const b of verts[i]) m = Math.max(m, Math.hypot(cells[a].pos![0] - cells[b].pos![0], cells[a].pos![1] - cells[b].pos![1]));
        value = Math.round(1000 * m) / 1000;
      } else value = 0;
      return { ...x, value };
    });
  }
  function edited(cells: Complex) {
    c = assignValues(cells);
    text = toText(c);
  }
  function applyText() {
    try {
      c = parseText(text);
      valuesBy = 'text';
      textError = null;
    } catch (e) {
      textError = (e as Error).message;
    }
  }

  // ---- Computing ----
  const lifetimes = $derived(lifetimesOf(c));
  const job = $derived.by((): Job | null => {
    if (c.length === 0) return null;
    if (zigzag) {
      const lifeIndptr = [0];
      const starts: number[] = [];
      const ends: number[] = [];
      for (const l of lifetimes) {
        for (const [a, b] of l) (starts.push(a), ends.push(b));
        lifeIndptr.push(starts.length);
      }
      return {
        pipeline: 'timed-zigzag',
        dimensions: Uint32Array.from(c.map((x) => x.dim)),
        indptr: Uint32Array.from(c.reduce((acc, x) => (acc.push(acc[acc.length - 1] + x.faces.length), acc), [0])),
        indices: Uint32Array.from(c.flatMap((x) => x.faces.map((f) => f.cell))),
        lifeIndptr: Uint32Array.from(lifeIndptr),
        starts: Float64Array.from(starts),
        ends: Float64Array.from(ends),
        maxDim,
        intersection,
      };
    }
    const indptr = [0];
    const indices: number[] = [];
    const coefficients: number[] = [];
    for (const x of c) {
      for (const f of x.faces) {
        indices.push(f.cell);
        coefficients.push(f.coeff);
      }
      indptr.push(indices.length);
    }
    return {
      pipeline: 'complex',
      dimensions: Uint32Array.from(c.map((x) => x.dim)),
      indptr: Uint32Array.from(indptr),
      indices: Uint32Array.from(indices),
      coefficients: Int32Array.from(coefficients),
      values: Float64Array.from(c.map((x) => x.value ?? NaN)),
      modulus,
      maxDim,
      extended,
      options: $state.snapshot(options),
    };
  });
  // Moving a vertex only changes values when they come from lengths or heights
  const jobKey = $derived(JSON.stringify([c.map((x) => [x.dim, x.faces, x.value, x.lifetimes]), modulus, maxDim, kind, intersection, options]));
  $effect(() => {
    jobKey;
    const j = untrack(() => job);
    if (runner.auto) untrack(() => runner.schedule(j));
  });

  const values = $derived(effectiveValues(c));
  const canDraw = $derived(drawable(c) || source === 'draw');
  /** A zigzag's span of time: from the first start to past the last finite end. */
  const times = $derived(lifetimes.flat(2).filter(Number.isFinite));
  const domain = $derived<[number, number]>(
    zigzag && times.length ? [Math.min(...times), Math.max(...times) + 1] : barDomain(runner.result?.barcode.bars ?? [], values),
  );
  const alive = $derived(zigzag ? (i: number) => runner.t !== null && lifetimes[i].some(([a, b]) => a <= runner.t! && runner.t! < b) : null);
  let lifetimeError = $state<string | null>(null);
  function setLifetimes(i: number, text: string) {
    try {
      const l = parseLifetimes(text);
      c = c.map((x, j) => (j === i ? { ...x, lifetimes: l } : x));
      lifetimeError = null;
    } catch (e) {
      lifetimeError = `${c[i].label}: ${(e as Error).message}`;
    }
  }
  const bar = $derived(runner.selected === null ? null : (runner.result?.barcode.bars[runner.selected] ?? null));
  const describe = (cell: number[]) => c[cell[0]]?.label ?? `cell ${cell[0]}`;
  const topDim = $derived(Math.max(0, ...c.map((x) => x.dim)));
</script>

<div class="layout">
  <div>
    <div class="panel">
      {#if canDraw}
        <ComplexView {c} {values} {alive} t={runner.t} {bar} tool={source === 'draw' && mode === 'draw' ? tool : null} onedit={edited} />
        <div style="margin: 0.6rem 0">
          <FiltrationSlider bind:t={runner.t} {domain} label={zigzag ? 'Time' : 'Value'} />
        </div>
      {/if}
      {#if c.length > 0 && c.length <= 90}
        <MatrixView {c} {values} {bar} {modulus} />
      {:else if c.length > 90}
        <p class="note">{c.length} cells: too many to draw the boundary matrix.</p>
      {/if}
      {#if !canDraw}
        <p class="note">This complex has no positions for its vertices (or cells above dimension 2), so only its matrix is drawn.</p>
      {/if}
    </div>

    <div class="panel secondary">
      <h3>Chain complex</h3>
      <SourceTabs bind:source drawLabel="Build" />
      {#if source === 'examples'}
        <div class="chips">
          {#each EXAMPLES as ex}
            <button class:on={exampleId === ex.id} onclick={() => useExample(ex.id)}>{ex.name}</button>
          {/each}
        </div>
        <p class="note">{EXAMPLES.find((e) => e.id === exampleId)?.about}</p>
      {:else if source === 'random'}
        <label class="field"><span>Vertices</span><input type="range" min="4" max="120" bind:value={randomN} onchange={() => useRandom()} /><span>{randomN}</span></label>
        <label class="field"><span>Edge length</span><input type="range" min="0.05" max="0.6" step="0.01" bind:value={randomRadius} onchange={() => useRandom()} /><span>≤ {randomRadius}</span></label>
        <label class="field"><span>Values</span>
          <select bind:value={randomValues} onchange={() => useRandom()}>
            <option value="rips">diameter (Rips-like)</option>
            <option value="height">random vertex heights (lower star)</option>
          </select>
        </label>
        <div class="field"><span>Seed {seed}</span><button onclick={() => useRandom(true)}>New complex</button></div>
        <p class="note">Random points, an edge for each close pair, and a triangle for every three mutually close points (no tetrahedra, so only H₀ and H₁ are meaningful).</p>
      {:else if source === 'upload'}
        <FileDrop accept=".txt,.cplx" onfile={upload}>
          {FORMAT_HELP}
          <pre>{`a 0 0 @ 0 0
b 0 0 @ 1 0
c 0 1 @ 0.5 0.8
ab 1 1 : -a b
bc 1 1 : -b c
ac 1 2 : -a c
abc 2 _ : ab bc -ac`}</pre>
        </FileDrop>
        {#if uploadError}<p class="error">{uploadError}</p>{/if}
      {:else}
        <div class="tools">
          <button class:on={mode === 'draw'} onclick={() => (mode = 'draw')}>Draw</button>
          <button class:on={mode === 'text'} onclick={() => { mode = 'text'; text = toText(c); }}>Edit as text</button>
        </div>
        {#if mode === 'draw'}
          <div class="tools" style="margin-top: 0.4rem">
            <button class:on={tool === 'vertex'} onclick={() => (tool = 'vertex')}>Vertices</button>
            <button class:on={tool === 'edge'} onclick={() => (tool = 'edge')}>Edges</button>
            <button class:on={tool === 'triangle'} onclick={() => (tool = 'triangle')}>Triangles</button>
            <button class:on={tool === 'move'} onclick={() => (tool = 'move')}>Move</button>
            <button class:on={tool === 'delete'} onclick={() => (tool = 'delete')}>Delete</button>
            <button onclick={() => edited([])}>Clear</button>
          </div>
          <label class="field"><span>Values</span>
            <select bind:value={valuesBy} onchange={() => edited(c)}>
              <option value="order">the order cells were added</option>
              <option value="length">diameter (Rips-like)</option>
              <option value="height">vertex height (lower star)</option>
              <option value="text" disabled={valuesBy !== 'text'}>as edited in the text</option>
            </select>
          </label>
          <p class="note">
            {tool === 'vertex' ? 'Click to add a vertex.' : tool === 'edge' ? 'Click two vertices to join them.' : tool === 'triangle' ? 'Click three vertices to fill a triangle (missing edges are added).' : tool === 'move' ? 'Drag vertices.' : 'Click a cell to delete it and everything on it.'}
          </p>
        {:else}
          <textarea class="code" rows="12" bind:value={text} spellcheck="false"></textarea>
          <div class="compute-row" style="margin-top: 0.3rem">
            <button onclick={applyText}>Apply</button>
            <span class="note" style="margin: 0">{FORMAT_HELP.split('\n')[0]}</span>
          </div>
          {#if textError}<p class="error">{textError}</p>{/if}
        {/if}
      {/if}
    </div>
  </div>

  <div>
    <div class="panel">
      <Results result={runner.result} error={runner.error} running={runner.running} {domain} bind:selected={runner.selected} bind:t={runner.t} {describe} name="complex"
        badge="{zigzag ? 'Zigzag barcode' : extended ? 'Extended barcode' : 'Barcode'} · {zigzag ? '𝔽2' : modulus === 0 ? 'ℤ' : `𝔽${modulus}`}" />
    </div>
    {#if runner.result && kind === 'ordinary' && runner.result.barcode.bars.length > 0}
      <div class="panel secondary">
        <SpectralTable bars={runner.result.barcode.bars} {values} topDim={topDim} />
      </div>
    {/if}

    <div class="panel secondary">
      <h3>Compute</h3>
      <div class="field"><span>Compute</span>
        <Segmented
          label="What to compute"
          bind:value={kind}
          options={[
            { id: 'ordinary', label: 'Persistence', title: 'The filtration by value' },
            { id: 'extended', label: 'Extended', title: 'Up through the filtration, then back down' },
            { id: 'zigzag', label: 'Zigzag', title: 'Each cell over its lifetimes' },
          ]}
          onchange={(k) => k === 'zigzag' && (runner.t = domain[0])}
        />
      </div>
      {#if !zigzag}<label class="field"><span>Coefficients</span>
        <select bind:value={modulus}>
          {#each [2, 3, 5, 7] as p}<option value={p}>𝔽{p}</option>{/each}
          <option value={0}>ℤ (the integers: torsion)</option>
        </select>
      </label>{/if}
      <label class="field"><span>Up to dimension</span>
        <select bind:value={maxDim}>
          <option value={null}>all (H₀–H{['₀', '₁', '₂', '₃', '₄', '₅'][topDim] ?? topDim})</option>
          {#each Array.from({ length: topDim + 1 }, (_, d) => d) as d}<option value={d}>{d}</option>{/each}
        </select>
      </label>
      {#if zigzag}
        <div class="field"><span>Join</span>
          <Segmented label="Join" value={intersection ? 'intersection' : 'union'} options={JOINS} onchange={(j) => (intersection = j === 'intersection')} />
        </div>
        <More>
          {#snippet lead()}Each cell lives over its lifetimes, start–end below; the slider moves through time.{/snippet}
          A cell is there when start ≤ t &lt; end for one of its lifetimes (by default from its value on, which makes this
          ordinary persistence), and its faces must be there whenever it is. At each time something changes, the zigzag
          passes through the {intersection ? 'intersection' : 'union'} of the complexes before and after, so a class can
          live for an instant. Over Z/2, by FastZigzag (Dey and Hou), as <code>phlite.complexes.timed_zigzag</code>; in the
          text format, <code>~ 0-3 5-inf</code>.
        </More>
        {#if c.length <= 80}
          <div class="lifetimes">
            {#each c as x, i}
              <label><span>{x.label}</span><input type="text" value={formatLifetimes(lifetimes[i])} onchange={(e) => setLifetimes(i, e.currentTarget.value)} /></label>
            {/each}
          </div>
          {#if lifetimeError}<p class="error">{lifetimeError}</p>{/if}
        {:else}
          <p class="note">Too many cells to list: give lifetimes in the text (Build → Edit as text), ~ 0-3 5-inf.</p>
        {/if}
      {/if}
      {#if extended}
        <More>
          {#snippet lead()}Up through the filtration, then back down, so that every class dies.{/snippet}
          Each cell comes back at the least value of it and its faces: ordinary and relative bars, and extended bars for
          the whole complex's homology (Ext⁺ for a component, from its lowest value to its highest; Ext⁻ for a loop of a
          graph, from its highest to its lowest). With vertex heights, the classical setting: lower-star up, upper-star
          down. phlite.complexes' <code>extended_persistence</code>.
        </More>
      {/if}
      {#if !zigzag}<Options bind:options defaults={COMPLEX} />{/if}
      <ComputeRow {runner} {job} />
    </div>
  </div>
</div>

<style>
  .lifetimes { display: grid; grid-template-columns: repeat(auto-fill, minmax(9rem, 1fr)); gap: 0.25rem 0.6rem; max-height: 14rem; overflow-y: auto; margin-bottom: 0.4rem; }
  .lifetimes label { display: flex; align-items: center; gap: 0.3rem; font-size: 0.85rem; }
  .lifetimes span { min-width: 2.2rem; color: var(--muted); }
  .lifetimes input { width: 100%; min-width: 0; font-family: monospace; font-size: 0.8rem; }
  textarea { width: 100%; font-size: 0.85rem; margin-top: 0.4rem; }
</style>
