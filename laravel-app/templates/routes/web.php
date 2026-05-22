<?php
/*
| Append these routes to routes/web.php in the target Laravel application.
*/

use App\Http\Controllers\FloorPlanController;
use Illuminate\Support\Facades\Route;

Route::get   ('/floorplans',                [FloorPlanController::class, 'index' ])->name('floorplan.index');
Route::post  ('/floorplans',                [FloorPlanController::class, 'store' ])->name('floorplan.store');
Route::get   ('/floorplans/{floorPlan}',    [FloorPlanController::class, 'show'  ])->name('floorplan.show');
Route::get   ('/floorplans/{floorPlan}/json',   [FloorPlanController::class, 'json'  ])->name('floorplan.json');
Route::get   ('/floorplans/{floorPlan}/status', [FloorPlanController::class, 'status'])->name('floorplan.status');
