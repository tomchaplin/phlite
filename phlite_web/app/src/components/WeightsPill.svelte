<script lang="ts">
  // What the data's numbers mean in the computation chosen: a short label, with the explanation behind it.
  import type { Snippet } from 'svelte';
  let { label, children }: { label: string; children: Snippet } = $props();
</script>

<details class="pill">
  <summary title="What the weights mean here">{label} <span class="q" aria-hidden="true">?</span></summary>
  <div class="pop" role="note">{@render children()}</div>
</details>

<style>
  .pill { position: relative; display: inline-block; }
  summary {
    display: inline-flex; align-items: center; gap: 0.4rem; list-style: none; cursor: pointer;
    font-size: 0.8rem; padding: 0.15rem 0.25rem 0.15rem 0.65rem; border: 1px solid var(--line); border-radius: 999px;
    background: var(--panel2);
  }
  summary::-webkit-details-marker { display: none; }
  summary:hover { border-color: var(--accent); }
  .q {
    display: inline-flex; align-items: center; justify-content: center; width: 1.1rem; height: 1.1rem; border-radius: 50%;
    border: 1px solid var(--line); background: var(--panel); color: var(--accent); font-weight: 700; font-size: 0.72rem;
  }
  .pop {
    position: absolute; right: 0; top: calc(100% + 0.35rem); z-index: 5; width: min(20rem, 80vw);
    background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 0.6rem 0.75rem;
    box-shadow: 0 6px 20px rgb(0 0 0 / 0.15); font-size: 0.85rem; line-height: 1.45;
  }
</style>
