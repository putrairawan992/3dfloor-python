<?php

return [
    /*
    |--------------------------------------------------------------------------
    | Python Floorplan-AI service
    |--------------------------------------------------------------------------
    | Base URL of the FastAPI service that performs wall detection +
    | Blueprint3D JSON conversion. The /convert endpoint accepts a multipart
    | image upload + form fields (backend, scale_mode, ...).
    */
    'service_url' => env('FLOORPLAN_AI_URL', 'http://127.0.0.1:8001'),

    'timeout_seconds' => env('FLOORPLAN_AI_TIMEOUT', 120),

    'default_backend'    => env('FLOORPLAN_AI_BACKEND', 'classical'),
    'default_scale_mode' => env('FLOORPLAN_AI_SCALE_MODE', 'fallback'),

    'storage_disk' => env('FLOORPLAN_AI_DISK', 'local'),
];
