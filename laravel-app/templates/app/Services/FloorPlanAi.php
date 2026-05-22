<?php

namespace App\Services;

use Illuminate\Http\Client\PendingRequest;
use Illuminate\Http\Client\Response;
use Illuminate\Support\Facades\Http;
use Illuminate\Support\Facades\Storage;
use RuntimeException;

/**
 * Thin HTTP wrapper around the Python floorplan-ai FastAPI service.
 */
class FloorPlanAi
{
    public function client(): PendingRequest
    {
        return Http::baseUrl(config('floorplan.service_url'))
            ->timeout((int) config('floorplan.timeout_seconds'));
    }

    public function health(): array
    {
        return $this->client()->get('/health')->throw()->json();
    }

    /**
     * @param  array{
     *   backend?: string,
     *   scale_mode?: string,
     *   cm_per_pixel?: float|null,
     *   calib_x1?: float|null, calib_y1?: float|null,
     *   calib_x2?: float|null, calib_y2?: float|null,
     *   calib_cm?: float|null,
     * }  $opts
     * @return array  decoded response from the Python service.
     */
    public function convertFromDisk(string $storagePath, array $opts = []): array
    {
        $disk = Storage::disk(config('floorplan.storage_disk'));
        if (!$disk->exists($storagePath)) {
            throw new RuntimeException("Source image not found: $storagePath");
        }

        $absolutePath = $disk->path($storagePath);
        $filename     = basename($storagePath);

        $form = array_filter([
            'backend'      => $opts['backend']    ?? config('floorplan.default_backend'),
            'scale_mode'   => $opts['scale_mode'] ?? config('floorplan.default_scale_mode'),
            'cm_per_pixel' => $opts['cm_per_pixel'] ?? null,
            'calib_x1'     => $opts['calib_x1']  ?? null,
            'calib_y1'     => $opts['calib_y1']  ?? null,
            'calib_x2'     => $opts['calib_x2']  ?? null,
            'calib_y2'     => $opts['calib_y2']  ?? null,
            'calib_cm'     => $opts['calib_cm']  ?? null,
        ], fn ($v) => $v !== null);

        $request = $this->client()->attach(
            'image',
            file_get_contents($absolutePath),
            $filename
        );

        $response = $request->post('/convert', $form);

        $this->guardResponse($response);

        return $response->json();
    }

    protected function guardResponse(Response $response): void
    {
        if ($response->failed()) {
            $msg = $response->json('detail') ?? $response->body();
            throw new RuntimeException("FloorplanAi error ({$response->status()}): $msg");
        }
    }
}
