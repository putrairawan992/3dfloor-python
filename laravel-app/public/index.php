<?php
/**
 * Standalone PHP demo (no Composer required).
 *
 * Mimics the routing pattern of Laravel so the code is easy to port:
 *   GET  /                    -> upload form
 *   POST /upload              -> handle upload + call Python /convert
 *   GET  /plan/{id}           -> JSON of a stored plan
 *   GET  /viewer/{id}         -> 3D Blueprint3D viewer for a plan
 *   GET  /pixel3d              -> Pixel-to-3D direct viewer (no Python needed)
 *   GET  /source/{id}         -> raw source image
 *
 * Storage:
 *   ../storage/sources/{id}.{ext}  -> uploaded original image
 *   ../storage/plans/{id}.json     -> Blueprint3D JSON output
 *
 * Run with PHP's built-in server (use router.php for faster static assets):
 *   cd laravel-app/public
 *   php -S 127.0.0.1:8000 router.php
 */

declare(strict_types=1);

// Allow up to 5 minutes for the Python service to respond.
set_time_limit(300);

const PY_SERVICE_URL = 'http://127.0.0.1:8007';
const STORAGE_BASE   = __DIR__ . '/../storage';

$method = $_SERVER['REQUEST_METHOD'] ?? 'GET';
$uri    = parse_url($_SERVER['REQUEST_URI'] ?? '/', PHP_URL_PATH) ?: '/';

if ($method === 'GET' && $uri === '/') {
    render_upload_form();
    exit;
}

if ($method === 'POST' && $uri === '/upload') {
    handle_upload();
    exit;
}

if (preg_match('#^/plan/([a-f0-9-]+)$#i', $uri, $m)) {
    serve_plan_json($m[1]);
    exit;
}

if (preg_match('#^/source/([a-f0-9-]+)$#i', $uri, $m)) {
    serve_source_image($m[1]);
    exit;
}

if (preg_match('#^/viewer/([a-f0-9-]+)$#i', $uri, $m)) {
    render_viewer($m[1]);
    exit;
}

if ($uri === '/pixel3d' || $uri === '/pixel3d/') {
    header('Content-Type: text/html; charset=utf-8');
    readfile(__DIR__ . '/../views/pixel3d.html');
    exit;
}

// Proxy pixel3d image upload to Python /convert/pixel endpoint
if ($method === 'POST' && $uri === '/pixel3d/convert') {
    handle_pixel3d_convert();
    exit;
}

if ($uri === '/blueprint3d' || $uri === '/blueprint3d/') {
    $masterDir = __DIR__ . '/../../blueprint3d-master/blueprint3d-master/example';
    header('Content-Type: text/html; charset=utf-8');
    readfile($masterDir . '/index.html');
    exit;
}

// Serve static assets for the master Blueprint3D example
if (preg_match('#^/blueprint3d/(.+)$#', $uri, $m)) {
    $masterDir = __DIR__ . '/../../blueprint3d-master/blueprint3d-master/example';
    $assetPath = $masterDir . '/' . $m[1];
    if (file_exists($assetPath) && is_file($assetPath)) {
        $ext = strtolower(pathinfo($assetPath, PATHINFO_EXTENSION));
        $mimes = ['js'=>'application/javascript','css'=>'text/css','png'=>'image/png',
                  'jpg'=>'image/jpeg','svg'=>'image/svg+xml','woff'=>'font/woff',
                  'ttf'=>'font/ttf','json'=>'application/json','glb'=>'model/gltf-binary'];
        header('Content-Type: ' . ($mimes[$ext] ?? 'application/octet-stream'));
        readfile($assetPath);
        exit;
    }
}

http_response_code(404);
echo "Not Found: " . htmlspecialchars($uri);

/* ------------------------------------------------------------------ */
/* Handlers                                                            */
/* ------------------------------------------------------------------ */

function render_upload_form(): void
{
    $tpl = file_get_contents(__DIR__ . '/../views/upload.html');
    echo $tpl;
}

function handle_pixel3d_convert(): void
{
    if (!isset($_FILES['image']) || $_FILES['image']['error'] !== UPLOAD_ERR_OK) {
        http_response_code(400);
        echo json_encode(['error' => 'Upload failed']);
        return;
    }

    $ch = curl_init(PY_SERVICE_URL . '/convert/pixel');
    curl_setopt_array($ch, [
        CURLOPT_POST => true,
        CURLOPT_RETURNTRANSFER => true,
        CURLOPT_TIMEOUT => 120,
        CURLOPT_POSTFIELDS => [
            'image' => new CURLFile(
                $_FILES['image']['tmp_name'],
                $_FILES['image']['type'],
                $_FILES['image']['name']
            ),
        ],
    ]);
    $response = curl_exec($ch);
    $httpCode = curl_getinfo($ch, CURLINFO_HTTP_CODE);
    curl_close($ch);

    if ($httpCode !== 200) {
        http_response_code(502);
        echo json_encode(['error' => 'Python service error', 'response' => $response]);
        return;
    }

    header('Content-Type: application/json');
    echo $response;
}

function handle_upload(): void
{
    if (!isset($_FILES['image']) || $_FILES['image']['error'] !== UPLOAD_ERR_OK) {
        http_response_code(400);
        echo "Upload error: " . ($_FILES['image']['error'] ?? 'no file');
        return;
    }

    $id = uuid();
    $sourceDir = STORAGE_BASE . '/sources';
    $plansDir  = STORAGE_BASE . '/plans';
    @mkdir($sourceDir, 0777, true);
    @mkdir($plansDir, 0777, true);

    $ext = pathinfo($_FILES['image']['name'], PATHINFO_EXTENSION) ?: 'png';
    $srcPath = $sourceDir . '/' . $id . '.' . $ext;
    if (!move_uploaded_file($_FILES['image']['tmp_name'], $srcPath)) {
        http_response_code(500);
        echo "Failed to save upload";
        return;
    }

    $form = [
        'image'        => new CURLFile($srcPath, $_FILES['image']['type'], $_FILES['image']['name']),
        'backend'      => $_POST['backend']    ?? 'classical',
        'scale_mode'   => $_POST['scale_mode'] ?? 'fallback',
    ];
    if (!empty($_POST['cm_per_pixel'])) { $form['cm_per_pixel'] = $_POST['cm_per_pixel']; }
    if (!empty($_POST['calib_x1']))     { $form['calib_x1']    = $_POST['calib_x1']; }
    if (!empty($_POST['calib_y1']))     { $form['calib_y1']    = $_POST['calib_y1']; }
    if (!empty($_POST['calib_x2']))     { $form['calib_x2']    = $_POST['calib_x2']; }
    if (!empty($_POST['calib_y2']))     { $form['calib_y2']    = $_POST['calib_y2']; }
    if (!empty($_POST['calib_cm']))     { $form['calib_cm']    = $_POST['calib_cm']; }

    $ch = curl_init(PY_SERVICE_URL . ($form['backend'] === 'pixel' ? '/convert/pixel' : '/convert'));
    curl_setopt_array($ch, [
        CURLOPT_RETURNTRANSFER => true,
        CURLOPT_POST           => true,
        CURLOPT_POSTFIELDS     => $form,
        CURLOPT_TIMEOUT        => 300,
        CURLOPT_CONNECTTIMEOUT => 10,
    ]);
    $body  = curl_exec($ch);
    $code  = curl_getinfo($ch, CURLINFO_RESPONSE_CODE);
    $error = curl_error($ch);
    curl_close($ch);

    if ($body === false || $code >= 400) {
        http_response_code(502);
        echo "Python service error ($code): " . ($error ?: $body);
        return;
    }

    $result = json_decode($body, true);
    if (!is_array($result) || !isset($result['blueprint3d'])) {
        http_response_code(502);
        echo "Bad response from Python service";
        return;
    }

    file_put_contents(
        $plansDir . '/' . $id . '.json',
        json_encode($result['blueprint3d'], JSON_PRETTY_PRINT)
    );
    file_put_contents(
        $plansDir . '/' . $id . '.meta.json',
        json_encode([
            'id'         => $id,
            'created_at' => date('c'),
            'source_ext' => $ext,
            'stats'      => $result['stats'] ?? null,
        ], JSON_PRETTY_PRINT)
    );

    header('Location: /viewer/' . $id);
    exit;
}

function serve_plan_json(string $id): void
{
    $path = STORAGE_BASE . '/plans/' . $id . '.json';
    if (!is_file($path)) {
        http_response_code(404);
        echo "Plan not found";
        return;
    }
    header('Content-Type: application/json');
    readfile($path);
}

function serve_source_image(string $id): void
{
    $candidates = glob(STORAGE_BASE . '/sources/' . $id . '.*');
    if (!$candidates) {
        http_response_code(404);
        echo "Source not found";
        return;
    }
    $path = $candidates[0];
    $ext  = strtolower(pathinfo($path, PATHINFO_EXTENSION));
    $mime = ['png' => 'image/png', 'jpg' => 'image/jpeg', 'jpeg' => 'image/jpeg', 'gif' => 'image/gif'];
    header('Content-Type: ' . ($mime[$ext] ?? 'application/octet-stream'));
    readfile($path);
}

function render_viewer(string $id): void
{
    $metaPath = STORAGE_BASE . '/plans/' . $id . '.meta.json';
    $meta = is_file($metaPath) ? json_decode(file_get_contents($metaPath), true) : null;

    $tpl = file_get_contents(__DIR__ . '/../views/viewer.html');
    $stats = $meta['stats'] ?? [];
    $tpl = strtr($tpl, [
        '{{PLAN_URL}}'   => '/plan/' . $id,
        '{{SOURCE_URL}}' => '/source/' . $id,
        '{{PLAN_ID}}'    => $id,
        '{{CORNERS}}'    => (string)($stats['corners']      ?? '?'),
        '{{WALLS}}'      => (string)($stats['walls']        ?? '?'),
        '{{BACKEND}}'    => (string)($stats['backend']      ?? '?'),
        '{{SCALE}}'      => (string)($stats['scale_method'] ?? '?'),
        '{{CMPX}}'       => isset($stats['cm_per_pixel']) ? number_format($stats['cm_per_pixel'], 4) : '?',
    ]);
    echo $tpl;
}

/* ------------------------------------------------------------------ */
/* Utils                                                               */
/* ------------------------------------------------------------------ */

function uuid(): string
{
    $data = random_bytes(16);
    $data[6] = chr((ord($data[6]) & 0x0f) | 0x40);
    $data[8] = chr((ord($data[8]) & 0x3f) | 0x80);
    return vsprintf('%s%s-%s-%s-%s-%s%s%s', str_split(bin2hex($data), 4));
}
