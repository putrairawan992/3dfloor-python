@extends('layouts.app')

@section('content')
<div class="container py-5">
  <h1 class="h3 mb-4">Floor Plan Converter</h1>

  <div class="card shadow-sm">
    <div class="card-body">
      <form action="{{ route('floorplan.store') }}" method="POST" enctype="multipart/form-data">
        @csrf

        <div class="mb-3">
          <label class="form-label">Floor plan image</label>
          <input type="file" name="image" accept="image/*" class="form-control" required>
        </div>

        <div class="row g-3">
          <div class="col-md-4">
            <label class="form-label">Name</label>
            <input type="text" name="name" class="form-control" placeholder="e.g. House A, Floor 1">
          </div>
          <div class="col-md-4">
            <label class="form-label">Backend</label>
            <select name="backend" class="form-select">
              <option value="classical">Classical OpenCV</option>
              <option value="cubicasa">CubiCasa5K</option>
              <option value="structuredformer">StructuredFormer / RoomFormer</option>
            </select>
          </div>
          <div class="col-md-4">
            <label class="form-label">Scale mode</label>
            <select name="scale_mode" class="form-select" id="scaleMode">
              <option value="fallback">Fallback (estimated)</option>
              <option value="manual">Manual (cm/px)</option>
              <option value="points">2-point calibration</option>
              <option value="ocr">Auto OCR</option>
            </select>
          </div>
        </div>

        <div class="row g-3 mt-2 d-none" data-section="manual">
          <div class="col-md-4">
            <label class="form-label">cm per pixel</label>
            <input type="number" step="0.001" name="cm_per_pixel" class="form-control">
          </div>
        </div>

        <div class="row g-3 mt-2 d-none" data-section="points">
          <div class="col"><input type="number" name="calib_x1" class="form-control" placeholder="x1"></div>
          <div class="col"><input type="number" name="calib_y1" class="form-control" placeholder="y1"></div>
          <div class="col"><input type="number" name="calib_x2" class="form-control" placeholder="x2"></div>
          <div class="col"><input type="number" name="calib_y2" class="form-control" placeholder="y2"></div>
          <div class="col"><input type="number" name="calib_cm" class="form-control" placeholder="distance (cm)"></div>
        </div>

        <button class="btn btn-primary mt-4" type="submit">Convert</button>
      </form>
    </div>
  </div>

  @if ($plans->count())
    <h2 class="h5 mt-5">Recent Plans</h2>
    <div class="list-group">
      @foreach ($plans as $p)
        <a href="{{ route('floorplan.show', $p) }}" class="list-group-item list-group-item-action">
          <div class="d-flex justify-content-between">
            <div>
              <strong>{{ $p->name ?: $p->id }}</strong>
              <small class="text-muted ms-2">{{ $p->created_at->diffForHumans() }}</small>
            </div>
            <span class="badge bg-secondary">{{ $p->status }}</span>
          </div>
          <small class="text-muted">
            corners: {{ $p->corners_count ?? '—' }} · walls: {{ $p->walls_count ?? '—' }}
            @if ($p->scale_method) · scale: {{ $p->scale_method }} ({{ number_format($p->cm_per_pixel, 4) }} cm/px) @endif
          </small>
        </a>
      @endforeach
    </div>
  @endif
</div>

<script>
  const sel = document.getElementById('scaleMode');
  function refresh() {
    document.querySelectorAll('[data-section]').forEach(el => {
      el.classList.toggle('d-none', el.dataset.section !== sel.value);
    });
  }
  sel.addEventListener('change', refresh);
  refresh();
</script>
@endsection
