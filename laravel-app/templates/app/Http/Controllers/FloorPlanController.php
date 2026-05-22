<?php

namespace App\Http\Controllers;

use App\Jobs\ProcessFloorPlanJob;
use App\Models\FloorPlan;
use Illuminate\Http\RedirectResponse;
use Illuminate\Http\Request;
use Illuminate\Support\Facades\Storage;
use Illuminate\View\View;

class FloorPlanController extends Controller
{
    public function index(): View
    {
        $plans = FloorPlan::latest()->limit(20)->get();
        return view('floorplan.upload', compact('plans'));
    }

    public function store(Request $request): RedirectResponse
    {
        $data = $request->validate([
            'image'         => 'required|image|max:20480',
            'name'          => 'nullable|string|max:120',
            'backend'       => 'nullable|in:classical,cubicasa',
            'scale_mode'    => 'nullable|in:fallback,manual,points,ocr',
            'cm_per_pixel'  => 'nullable|numeric|min:0.001',
            'calib_x1'      => 'nullable|numeric',
            'calib_y1'      => 'nullable|numeric',
            'calib_x2'      => 'nullable|numeric',
            'calib_y2'      => 'nullable|numeric',
            'calib_cm'      => 'nullable|numeric|min:1',
        ]);

        $path = $request->file('image')->store(
            'floorplans/sources',
            config('floorplan.storage_disk')
        );

        $plan = FloorPlan::create([
            'name'        => $data['name'] ?? $request->file('image')->getClientOriginalName(),
            'source_path' => $path,
            'backend'     => $data['backend']    ?? config('floorplan.default_backend'),
            'status'      => 'queued',
        ]);

        ProcessFloorPlanJob::dispatch($plan->id, array_filter([
            'backend'      => $data['backend']      ?? null,
            'scale_mode'   => $data['scale_mode']   ?? null,
            'cm_per_pixel' => $data['cm_per_pixel'] ?? null,
            'calib_x1'     => $data['calib_x1']     ?? null,
            'calib_y1'     => $data['calib_y1']     ?? null,
            'calib_x2'     => $data['calib_x2']     ?? null,
            'calib_y2'     => $data['calib_y2']     ?? null,
            'calib_cm'     => $data['calib_cm']     ?? null,
        ], fn ($v) => $v !== null));

        return redirect()->route('floorplan.show', $plan);
    }

    public function show(FloorPlan $floorPlan): View
    {
        return view('floorplan.show', ['plan' => $floorPlan]);
    }

    public function json(FloorPlan $floorPlan)
    {
        return response()->json($floorPlan->blueprint3d ?? [
            'floorplan' => ['corners' => (object) [], 'walls' => []],
            'items'     => [],
        ]);
    }

    public function status(FloorPlan $floorPlan)
    {
        return response()->json([
            'id'            => $floorPlan->id,
            'status'        => $floorPlan->status,
            'corners_count' => $floorPlan->corners_count,
            'walls_count'   => $floorPlan->walls_count,
            'scale_method'  => $floorPlan->scale_method,
            'error'         => $floorPlan->error,
        ]);
    }
}
