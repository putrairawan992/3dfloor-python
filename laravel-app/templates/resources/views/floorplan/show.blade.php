@extends('layouts.app')

@push('styles')
<link href="/bp3d/css/bootstrap.css" rel="stylesheet">
<link href="/bp3d/css/example.css" rel="stylesheet">
<style>
  *, *::before, *::after { box-sizing: border-box; }

  .bp3d-topbar {
    display: flex; align-items: center; gap: 12px;
    padding: 0 16px; height: 48px;
    background: #111827; border-bottom: 1px solid #374151;
  }

  .bp3d-shell {
    position: fixed;
    top: 96px; /* navbar (~48px) + bp3d-topbar (48px) */
    left: 0; right: 0; bottom: 0;
    display: grid;
    grid-template-columns: 1fr 1fr;
  }

  .bp3d-source {
    background: #0a0f1c;
    border-right: 1px solid #374151;
    display: flex; flex-direction: column;
    overflow: hidden;
  }
  .bp3d-source .panel-head {
    padding: 8px 12px;
    background: #111827; border-bottom: 1px solid #374151;
    font-size: 11px; color: #9ca3af;
    text-transform: uppercase; letter-spacing: .05em;
    flex-shrink: 0;
  }
  .bp3d-source .img-wrap {
    flex: 1; overflow: hidden;
    display: flex; align-items: center; justify-content: center;
    padding: 12px;
  }
  .bp3d-source img {
    max-width: 100%; max-height: 100%;
    object-fit: contain;
    border: 1px solid #334155; background: #fff; border-radius: 4px;
  }

  .bp3d-render {
    display: flex; flex-direction: column;
    background: #1f2937; overflow: hidden;
  }
  .bp3d-render #viewer { flex: 1; position: relative; overflow: hidden; }
  .bp3d-render #floorplanner {
    position: absolute; inset: 0; display: none; background: #fff;
  }
</style>
@endpush

@section('content')
<div class="bp3d-topbar">
  <a href="{{ route('floorplan.index') }}" class="btn btn-sm btn-outline-light">← Back</a>
  <strong class="text-white">{{ $plan->name ?: $plan->id }}</strong>
  <span class="badge bg-{{ $plan->status === 'ready' ? 'success' : ($plan->status === 'failed' ? 'danger' : 'warning text-dark') }}">{{ $plan->status }}</span>
  <span class="text-muted small">
    corners: {{ $plan->corners_count ?? '—' }} ·
    walls: {{ $plan->walls_count ?? '—' }} ·
    scale: {{ $plan->scale_method ?? '—' }}
    ({{ $plan->cm_per_pixel ? number_format($plan->cm_per_pixel, 4) : '—' }} cm/px)
  </span>
  <div class="ms-auto d-flex gap-1">
    <a href="{{ route('floorplan.json', $plan) }}" class="btn btn-sm btn-outline-light" target="_blank">JSON</a>
    <button class="btn btn-sm btn-outline-light" id="btn-2d">2D</button>
    <button class="btn btn-sm btn-light active" id="btn-3d">3D</button>
  </div>
</div>

<div class="bp3d-shell">

  <!-- Left: source image -->
  <div class="bp3d-source">
    <div class="panel-head">Source Image</div>
    <div class="img-wrap">
      @if ($plan->source_path)
        <img src="{{ Storage::disk(config('floorplan.storage_disk'))->url($plan->source_path) }}" alt="Source floor plan">
      @endif
    </div>
    @if ($plan->error)
      <div class="alert alert-danger m-2 small">{{ $plan->error }}</div>
    @endif
  </div>

  <!-- Right: 3D / 2D viewer -->
  <div class="bp3d-render">
    <div id="viewer">
      <div id="loading-modal" style="display:none"><h1>Loading…</h1></div>
    </div>
    <div id="floorplanner">
      <canvas id="floorplanner-canvas" style="width:100%; height:100%"></canvas>
    </div>
  </div>

</div>

<script src="/bp3d/js/three.min.js"></script>
<script src="/bp3d/js/blueprint3d.js"></script>
<script src="/bp3d/js/jquery.js"></script>
<script>
  const bp3d = new BP3D.Blueprint3d({
    floorplannerElement: 'floorplanner-canvas',
    threeElement: '#viewer',
    threeCanvasElement: 'three-canvas',
    textureDir: "/bp3d/rooms/textures/",
    widget: false,
  });

  @if ($plan->status === 'ready')
  fetch("{{ route('floorplan.json', $plan) }}")
    .then(r => r.text())
    .then(txt => bp3d.model.loadSerialized(txt));
  @else
  // Poll until the plan is ready or has failed.
  (function poll() {
    fetch("{{ route('floorplan.status', $plan) }}").then(r => r.json()).then(s => {
      if (s.status === 'ready') location.reload();
      else if (s.status !== 'failed') setTimeout(poll, 2000);
    });
  })();
  @endif

  document.getElementById('btn-2d').onclick = () => {
    document.getElementById('viewer').style.display = 'none';
    document.getElementById('floorplanner').style.display = 'block';
    document.getElementById('btn-2d').classList.add('active');
    document.getElementById('btn-3d').classList.remove('active');
  };
  document.getElementById('btn-3d').onclick = () => {
    document.getElementById('viewer').style.display = 'block';
    document.getElementById('floorplanner').style.display = 'none';
    document.getElementById('btn-3d').classList.add('active');
    document.getElementById('btn-2d').classList.remove('active');
  };
</script>
@endsection
