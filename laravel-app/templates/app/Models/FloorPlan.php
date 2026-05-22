<?php

namespace App\Models;

use Illuminate\Database\Eloquent\Concerns\HasUuids;
use Illuminate\Database\Eloquent\Model;
use Illuminate\Support\Facades\Storage;

class FloorPlan extends Model
{
    use HasUuids;

    public $incrementing = false;
    protected $keyType = 'string';

    protected $fillable = [
        'name',
        'source_path',
        'backend',
        'scale_method',
        'cm_per_pixel',
        'corners_count',
        'walls_count',
        'blueprint3d',
        'stats',
        'status',
        'error',
    ];

    protected $casts = [
        'blueprint3d'   => 'array',
        'stats'         => 'array',
        'cm_per_pixel'  => 'float',
        'corners_count' => 'integer',
        'walls_count'   => 'integer',
    ];

    public function sourceUrl(): ?string
    {
        if (!$this->source_path) return null;
        return Storage::disk(config('floorplan.storage_disk'))->url($this->source_path);
    }
}
