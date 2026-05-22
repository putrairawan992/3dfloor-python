<?php

namespace App\Jobs;

use App\Models\FloorPlan;
use App\Services\FloorPlanAi;
use Illuminate\Bus\Queueable;
use Illuminate\Contracts\Queue\ShouldQueue;
use Illuminate\Foundation\Bus\Dispatchable;
use Illuminate\Queue\InteractsWithQueue;
use Illuminate\Queue\SerializesModels;
use Throwable;

/**
 * Background job that calls the Python floorplan-ai service.
 *
 *  - Update floor_plan row to 'processing'
 *  - Call /convert
 *  - Persist blueprint3d JSON + stats
 *  - Mark row as 'ready' or 'failed'
 */
class ProcessFloorPlanJob implements ShouldQueue
{
    use Dispatchable, InteractsWithQueue, Queueable, SerializesModels;

    public int $tries = 3;
    public int $backoff = 30;
    public int $timeout = 180;

    public function __construct(
        public string $floorPlanId,
        public array $opts = [],
    ) {}

    public function handle(FloorPlanAi $ai): void
    {
        $plan = FloorPlan::find($this->floorPlanId);
        if (!$plan) return;

        $plan->update(['status' => 'processing', 'error' => null]);

        try {
            $resp = $ai->convertFromDisk($plan->source_path, $this->opts);
            $bp3d  = $resp['blueprint3d'] ?? null;
            $stats = $resp['stats']       ?? [];

            $plan->update([
                'status'        => 'ready',
                'blueprint3d'   => $bp3d,
                'stats'         => $stats,
                'backend'       => $stats['backend']        ?? $plan->backend,
                'scale_method'  => $stats['scale_method']   ?? null,
                'cm_per_pixel'  => $stats['cm_per_pixel']   ?? null,
                'corners_count' => $stats['corners']        ?? null,
                'walls_count'   => $stats['walls']          ?? null,
            ]);
        } catch (Throwable $e) {
            $plan->update(['status' => 'failed', 'error' => $e->getMessage()]);
            throw $e;
        }
    }
}
