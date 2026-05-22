<?php
/**
 * Router script for PHP's built-in server.
 *
 * Usage:
 *   php -S 127.0.0.1:8000 router.php
 *
 * This router serves static files (bp3d assets, images) directly without
 * executing index.php, which avoids the single-threaded PHP bottleneck for
 * every asset request. Only dynamic routes go through index.php.
 */

$uri = parse_url($_SERVER['REQUEST_URI'] ?? '/', PHP_URL_PATH) ?: '/';

// Serve static files directly if they exist on disk.
// PHP's built-in server does this automatically when no router is used,
// but with a router we must do it explicitly.
$file = __DIR__ . $uri;
if ($uri !== '/' && file_exists($file) && is_file($file)) {
    // Let PHP serve the file with the correct MIME type.
    return false;
}

// All dynamic routes go through index.php.
require __DIR__ . '/index.php';
