# Laravel Templates — Integration Guide

This folder contains ready-to-use Laravel files for a wall-conversion workflow.
The current phase focuses on converting floor plan images into Blueprint3D wall
geometry only. Furniture and item management should be handled in a later phase.

The templates are designed for the following architecture:

```
Browser  ──upload──►  Laravel  ──Http::post──►  Python (FastAPI :8007)
   ▲                     │                          │
   │                     ▼                          ▼
   └─ Blueprint3D ◄── floor_plans (DB) ◄── blueprint3d JSON
```

## File Mapping

| Template path                                                | Target in Laravel project                               |
|--------------------------------------------------------------|---------------------------------------------------------|
| `config/floorplan.php`                                       | `config/floorplan.php`                                  |
| `database/migrations/2026_05_18_000000_create_floor_plans_table.php` | `database/migrations/...create_floor_plans_table.php`   |
| `app/Models/FloorPlan.php`                                   | `app/Models/FloorPlan.php`                              |
| `app/Services/FloorPlanAi.php`                               | `app/Services/FloorPlanAi.php`                          |
| `app/Jobs/ProcessFloorPlanJob.php`                           | `app/Jobs/ProcessFloorPlanJob.php`                      |
| `app/Http/Controllers/FloorPlanController.php`               | `app/Http/Controllers/FloorPlanController.php`          |
| `routes/web.php`                                             | Append to `routes/web.php`                              |
| `resources/views/floorplan/upload.blade.php`                 | `resources/views/floorplan/upload.blade.php`            |
| `resources/views/floorplan/show.blade.php`                   | `resources/views/floorplan/show.blade.php`              |

Also copy the Blueprint3D assets from `viewer/blueprint3d/example/{js,css,rooms,models,fonts}` into `public/bp3d/`.

## Setup

1. **Create the storage symlink**
   ```bash
   php artisan storage:link
   ```

2. **Add the following variables to `.env`**
   ```env
   FLOORPLAN_AI_URL=http://127.0.0.1:8007
   FLOORPLAN_AI_BACKEND=classical
   FLOORPLAN_AI_SCALE_MODE=fallback
   QUEUE_CONNECTION=redis     # or database; defaults to sync in development
   ```

3. **Run database migrations**
   ```bash
   php artisan migrate
   ```

4. **Start the Python service**
   ```bash
   cd py-floorplan
   .venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8007 --workers 2
   ```

5. **Start the queue worker**
   ```bash
   php artisan queue:work --tries=3
   ```

6. **Open the application**
   ```
   http://your-laravel-app/floorplans
   ```

## Filament (CMS) Integration

Since `FloorPlan` is a standard Eloquent model, you can generate a Filament resource with:

```bash
php artisan make:filament-resource FloorPlan --generate
```

Recommended columns to expose: `name`, `status`, `corners_count`, `walls_count`, `scale_method`.  
For the `source_path` column, use:
```php
Tables\Columns\ImageColumn::make('source_path')->disk(config('floorplan.storage_disk'))
```

## Security Notes

- The Python service URL must remain internal — do not expose it to the public internet.
- Image MIME type validation is enforced in the controller via the `image` rule.
- The `max:20480` (20 MB) upload limit can be adjusted to suit your requirements.
- Consider applying rate limiting to the `floorplan.store` route to prevent abuse.
