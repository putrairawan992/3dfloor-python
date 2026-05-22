<?php

use Illuminate\Database\Migrations\Migration;
use Illuminate\Database\Schema\Blueprint;
use Illuminate\Support\Facades\Schema;

return new class extends Migration {
    public function up(): void
    {
        Schema::create('floor_plans', function (Blueprint $table) {
            $table->uuid('id')->primary();
            $table->string('name')->nullable();
            $table->string('source_path');
            $table->string('backend')->default('classical');
            $table->string('scale_method')->nullable();
            $table->double('cm_per_pixel')->nullable();
            $table->unsignedSmallInteger('corners_count')->nullable();
            $table->unsignedSmallInteger('walls_count')->nullable();
            $table->json('blueprint3d')->nullable();
            $table->json('stats')->nullable();
            $table->string('status')->default('pending');
            $table->text('error')->nullable();
            $table->timestamps();
        });
    }

    public function down(): void
    {
        Schema::dropIfExists('floor_plans');
    }
};
