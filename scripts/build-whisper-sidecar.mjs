#!/usr/bin/env node

/**
 * Cross-platform static whisper.cpp (`whisper-cli`) binary builder and verifier
 * for Leonardo Core.
 *
 * Outputs a single standalone binary with zero external DLL/dylib dependencies:
 *   - Default: dist/whisper-cli-<platform>[.exe]
 *   - Custom:  --out <file-path>
 *
 * Usage:
 *   node scripts/build-whisper-sidecar.mjs [--target <triple>] [--version <tag>] [--out <file-path>] [--force] [--placeholder]
 */

import { spawnSync } from 'node:child_process';
import { createWriteStream } from 'node:fs';
import {
  access,
  chmod,
  copyFile,
  mkdir,
  mkdtemp,
  readdir,
  rename,
  rm,
  stat,
  writeFile,
} from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..');
const DEFAULT_DIST_DIR = path.join(REPO_ROOT, 'dist');
const DEFAULT_WHISPER_VERSION = 'v1.9.6';

const TARGET_PLATFORM_NAMES = {
  'x86_64-pc-windows-msvc': 'windows-x64',
  'aarch64-apple-darwin': 'macos-arm64',
  'x86_64-apple-darwin': 'macos-x64',
  'x86_64-unknown-linux-gnu': 'linux-x64',
};

const SUPPORTED_TARGETS = new Set(Object.keys(TARGET_PLATFORM_NAMES));

/**
 * Detects the Rust target triple for the current host OS and architecture.
 * @returns {string}
 */
function detectHostTarget() {
  const { platform, arch } = process;

  if (platform === 'win32' && arch === 'x64') {
    return 'x86_64-pc-windows-msvc';
  }
  if (platform === 'darwin' && arch === 'arm64') {
    return 'aarch64-apple-darwin';
  }
  if (platform === 'darwin' && arch === 'x64') {
    return 'x86_64-apple-darwin';
  }
  if (platform === 'linux' && arch === 'x64') {
    return 'x86_64-unknown-linux-gnu';
  }

  throw new Error(
    `Unsupported host platform/architecture: ${platform}/${arch}. Pass --target <triple> explicitly.`,
  );
}

/**
 * Formats a file path relative to the repository root when inside the repo,
 * otherwise returns the full path.
 * @param {string} filePath
 * @returns {string}
 */
function formatDisplayPath(filePath) {
  const relative = path.relative(REPO_ROOT, filePath);
  if (relative && !relative.startsWith('..') && !path.isAbsolute(relative)) {
    return relative;
  }
  return filePath;
}

/**
 * Prints CLI usage instructions.
 */
function printUsage() {
  console.log(`Usage: node scripts/build-whisper-sidecar.mjs [options]

Options:
  --target <triple>  Target triple (${Array.from(SUPPORTED_TARGETS).join(', ')})
  --version <tag>    whisper.cpp release tag to build (default: ${DEFAULT_WHISPER_VERSION})
  --out <file-path>  Explicit output binary path (default: dist/whisper-cli-<platform>[.exe])
  --force            Overwrite and rebuild an existing binary or placeholder
  --placeholder      Create a non-functional placeholder file for CI checks
  -h, --help         Show this help message

Environment variables:
  WHISPER_VERSION    Override default whisper.cpp tag when --version is omitted
  WHISPER_SOURCE_URL Override the whisper.cpp source tarball URL
  CMAKE_GENERATOR    Override auto-detected CMake generator on Windows`);
}

/**
 * Parses CLI arguments.
 * @param {string[]} argv
 * @returns {{ target: string, version: string, out: string, force: boolean, placeholder: boolean, help: boolean }}
 */
function parseArgs(argv) {
  let target = '';
  let version = process.env.WHISPER_VERSION || DEFAULT_WHISPER_VERSION;
  let out = '';
  let force = false;
  let placeholder = false;
  let help = false;

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '--help' || arg === '-h') {
      help = true;
    } else if (arg === '--force') {
      force = true;
    } else if (arg === '--placeholder') {
      placeholder = true;
    } else if (arg === '--target') {
      const next = argv[i + 1];
      if (!next || next.startsWith('-')) {
        throw new Error('Missing value for --target.');
      }
      target = next;
      i += 1;
    } else if (arg.startsWith('--target=')) {
      target = arg.slice('--target='.length);
      if (!target) {
        throw new Error('Missing value for --target=.');
      }
    } else if (arg === '--version') {
      const next = argv[i + 1];
      if (!next || next.startsWith('-')) {
        throw new Error('Missing value for --version.');
      }
      version = next;
      i += 1;
    } else if (arg.startsWith('--version=')) {
      version = arg.slice('--version='.length);
      if (!version) {
        throw new Error('Missing value for --version=.');
      }
    } else if (arg === '--out') {
      const next = argv[i + 1];
      if (!next || next.startsWith('-')) {
        throw new Error('Missing value for --out.');
      }
      out = next;
      i += 1;
    } else if (arg.startsWith('--out=')) {
      out = arg.slice('--out='.length);
      if (!out) {
        throw new Error('Missing value for --out=.');
      }
    } else {
      throw new Error(`Unknown argument: ${arg}`);
    }
  }

  if (help) {
    return {
      target,
      version,
      out,
      force,
      placeholder,
      help,
    };
  }

  const resolvedTarget = target || detectHostTarget();
  if (!SUPPORTED_TARGETS.has(resolvedTarget)) {
    throw new Error(
      `Unsupported target triple "${resolvedTarget}". Supported targets: ${Array.from(SUPPORTED_TARGETS).join(', ')}.`,
    );
  }

  return {
    target: resolvedTarget,
    version,
    out,
    force,
    placeholder,
    help,
  };
}

/**
 * Checks whether a path exists on disk.
 * @param {string} filePath
 * @returns {Promise<boolean>}
 */
async function fileExists(filePath) {
  try {
    await access(filePath);
    return true;
  } catch (error) {
    if (error && typeof error === 'object' && 'code' in error && error.code === 'ENOENT') {
      return false;
    }
    throw error;
  }
}

/**
 * Computes output binary metadata for a target triple and optional explicit output path.
 * @param {string} target
 * @param {string} customOut
 * @returns {{ outputPath: string, binaryName: string, isWindows: boolean }}
 */
function getBinaryInfo(target, customOut) {
  const isWindows = target.includes('-windows-');
  const ext = isWindows ? '.exe' : '';
  const platformName = TARGET_PLATFORM_NAMES[target];
  const outputPath = customOut
    ? path.resolve(customOut)
    : path.join(DEFAULT_DIST_DIR, `whisper-cli-${platformName}${ext}`);

  return {
    outputPath,
    binaryName: `whisper-cli${ext}`,
    isWindows,
  };
}

/**
 * Executes a subprocess synchronously and throws on non-zero exit.
 * @param {string} command
 * @param {string[]} args
 * @param {import('node:child_process').SpawnSyncOptions} [options]
 */
function runCommand(command, args, options = {}) {
  const result = spawnSync(command, args, {
    stdio: 'inherit',
    ...options,
  });

  if (result.error) {
    throw new Error(`Failed to execute "${command}": ${result.error.message}`);
  }
  if (result.status !== 0) {
    throw new Error(`Command "${command} ${args.join(' ')}" exited with status ${result.status}.`);
  }
}

/**
 * Checks whether a command is invocable in PATH or at an explicit path.
 * @param {string} command
 * @param {string[]} [args]
 * @returns {boolean}
 */
function hasCommand(command, args = ['--version']) {
  const result = spawnSync(command, args, {
    stdio: 'ignore',
  });
  return !result.error && result.status === 0;
}

/**
 * Selects the tar executable, preferring Windows System32 bsdtar on win32 so
 * Windows drive-letter paths work reliably even when invoked from Git Bash.
 * @returns {string}
 */
function getTarCommand() {
  if (process.platform === 'win32') {
    const systemRoot = process.env.SystemRoot || process.env.SYSTEMROOT || 'C:\\Windows';
    const systemTar = path.join(systemRoot, 'System32', 'tar.exe');
    if (hasCommand(systemTar, ['--version'])) {
      return systemTar;
    }
  }
  return 'tar';
}

/**
 * Downloads a URL to a local file path.
 * @param {string} url
 * @param {string} destinationPath
 */
async function downloadFile(url, destinationPath) {
  console.log(`Downloading ${url}...`);
  const response = await fetch(url, {
    redirect: 'follow',
    headers: {
      'User-Agent': 'leonardo-core-whisper-builder',
    },
  });

  if (!response.ok) {
    throw new Error(`Download failed (${response.status} ${response.statusText}) for ${url}`);
  }
  if (!response.body) {
    throw new Error(`Empty response body when downloading ${url}`);
  }

  await pipeline(Readable.fromWeb(response.body), createWriteStream(destinationPath));
}

/**
 * Recursively searches a directory for a file with an exact basename.
 * @param {string} rootDir
 * @param {string} fileName
 * @returns {Promise<string | null>}
 */
async function findFileRecursive(rootDir, fileName) {
  const entries = await readdir(rootDir, { withFileTypes: true });
  for (const entry of entries) {
    const fullPath = path.join(rootDir, entry.name);
    if (entry.isFile() && entry.name.toLowerCase() === fileName.toLowerCase()) {
      return fullPath;
    }
    if (entry.isDirectory()) {
      const nested = await findFileRecursive(fullPath, fileName);
      if (nested) {
        return nested;
      }
    }
  }
  return null;
}

/**
 * Detects the best CMake generator arguments on Windows (Visual Studio / Ninja / NMake).
 * @returns {string[]}
 */
function detectWindowsGeneratorArgs() {
  const envGenerator = process.env.CMAKE_GENERATOR?.trim();
  if (envGenerator) {
    if (envGenerator.startsWith('Visual Studio')) {
      return ['-G', envGenerator, '-A', 'x64'];
    }
    return ['-G', envGenerator, '-DCMAKE_BUILD_TYPE=Release'];
  }

  // Probe available Visual Studio generators from CMake itself.
  const cmakeHelp = spawnSync('cmake', ['--help'], { encoding: 'utf8' });
  const helpText = `${cmakeHelp.stdout || ''}\n${cmakeHelp.stderr || ''}`;
  const vsGenerators = [];
  for (const line of helpText.split(/\r?\n/)) {
    const match = line.match(/^\s*\*?\s*(Visual Studio (\d+) \d{4})(?:\s+\[arch\])?\s*=/);
    if (match) {
      vsGenerators.push({ name: match[1], major: Number(match[2]) });
    }
  }

  // Query vswhere for an installed Visual Studio instance with C++ build tools.
  const programFilesX86 =
    process.env['ProgramFiles(x86)'] ||
    process.env['PROGRAMFILES(X86)'] ||
    'C:\\Program Files (x86)';
  const vswherePath = path.join(
    programFilesX86,
    'Microsoft Visual Studio',
    'Installer',
    'vswhere.exe',
  );
  const vswhere = spawnSync(
    vswherePath,
    [
      '-latest',
      '-products',
      '*',
      '-requires',
      'Microsoft.VisualStudio.Component.VC.Tools.x86.x64',
      '-property',
      'installationVersion',
    ],
    { encoding: 'utf8' },
  );

  if (!vswhere.error && vswhere.status === 0) {
    const versionText = (vswhere.stdout || '').trim();
    const majorMatch = versionText.match(/^(\d+)\./);
    if (majorMatch) {
      const installedMajor = Number(majorMatch[1]);
      const matchedGenerator = vsGenerators.find((gen) => gen.major === installedMajor);
      if (matchedGenerator) {
        console.log(`Detected Windows CMake generator: ${matchedGenerator.name} (-A x64)`);
        return ['-G', matchedGenerator.name, '-A', 'x64'];
      }
    }
  }

  // If cl.exe is already available in the shell environment (e.g. Developer Command Prompt),
  // prefer Ninja when present, otherwise NMake Makefiles.
  const hasCl = !spawnSync('where', ['cl.exe'], { stdio: 'ignore' }).status;
  if (hasCl) {
    if (hasCommand('ninja')) {
      console.log('Detected Windows CMake generator: Ninja (using cl.exe in PATH)');
      return ['-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release'];
    }
    console.log('Detected Windows CMake generator: NMake Makefiles (using cl.exe in PATH)');
    return ['-G', 'NMake Makefiles', '-DCMAKE_BUILD_TYPE=Release'];
  }

  // Fallback: let CMake choose its default Visual Studio generator with x64 architecture.
  console.log('Using default CMake generator with -A x64');
  return ['-A', 'x64'];
}

/**
 * Ensures the current host OS can compile the requested target triple.
 * @param {string} target
 */
function assertHostCanBuildTarget(target) {
  if (target === 'x86_64-pc-windows-msvc' && process.platform !== 'win32') {
    throw new Error(
      `Cannot build Windows target "${target}" on host platform "${process.platform}".`,
    );
  }
  if (
    (target === 'aarch64-apple-darwin' || target === 'x86_64-apple-darwin') &&
    process.platform !== 'darwin'
  ) {
    throw new Error(
      `Cannot build macOS target "${target}" on host platform "${process.platform}".`,
    );
  }
  if (target === 'x86_64-unknown-linux-gnu' && process.platform !== 'linux') {
    throw new Error(
      `Cannot build Linux target "${target}" on host platform "${process.platform}".`,
    );
  }
}

/**
 * Builds the target-specific CMake configure arguments.
 * @param {string} target
 * @param {string} sourceDir
 * @param {string} buildDir
 * @returns {string[]}
 */
function buildCmakeConfigureArgs(target, sourceDir, buildDir) {
  const args = [
    '-S',
    sourceDir,
    '-B',
    buildDir,
    '-DBUILD_SHARED_LIBS=OFF',
    '-DWHISPER_BUILD_EXAMPLES=ON',
    '-DWHISPER_BUILD_TESTS=OFF',
    '-DWHISPER_BUILD_SERVER=OFF',
    '-DGGML_NATIVE=OFF',
    '-DGGML_OPENMP=OFF',
  ];

  if (target === 'x86_64-pc-windows-msvc') {
    args.push(
      ...detectWindowsGeneratorArgs(),
      '-DGGML_STATIC=ON',
      '-DCMAKE_POLICY_DEFAULT_CMP0091=NEW',
      '-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded',
    );
  } else if (target === 'aarch64-apple-darwin') {
    args.push(
      '-DCMAKE_BUILD_TYPE=Release',
      '-DGGML_METAL=ON',
      '-DGGML_METAL_EMBED_LIBRARY=ON',
      '-DCMAKE_OSX_ARCHITECTURES=arm64',
      '-DCMAKE_OSX_DEPLOYMENT_TARGET=12.0',
    );
  } else if (target === 'x86_64-apple-darwin') {
    args.push(
      '-DCMAKE_BUILD_TYPE=Release',
      '-DGGML_METAL=OFF',
      '-DCMAKE_OSX_ARCHITECTURES=x86_64',
      '-DCMAKE_OSX_DEPLOYMENT_TARGET=12.0',
    );
  } else if (target === 'x86_64-unknown-linux-gnu') {
    args.push('-DCMAKE_BUILD_TYPE=Release');
  } else {
    throw new Error(`Unhandled target triple: ${target}`);
  }

  return args;
}

/**
 * Finds the extracted whisper.cpp source directory containing CMakeLists.txt.
 * @param {string} extractDir
 * @returns {Promise<string>}
 */
async function locateSourceDir(extractDir) {
  const entries = await readdir(extractDir, { withFileTypes: true });
  for (const entry of entries) {
    if (entry.isDirectory()) {
      const candidate = path.join(extractDir, entry.name);
      if (await fileExists(path.join(candidate, 'CMakeLists.txt'))) {
        return candidate;
      }
    }
  }
  if (await fileExists(path.join(extractDir, 'CMakeLists.txt'))) {
    return extractDir;
  }
  throw new Error(`Could not locate extracted whisper.cpp CMakeLists.txt inside ${extractDir}.`);
}

/**
 * Locates the compiled whisper-cli binary inside a CMake build directory.
 * @param {string} buildDir
 * @param {string} binaryName
 * @returns {Promise<string>}
 */
async function locateBuiltBinary(buildDir, binaryName) {
  const preferredCandidates = [
    path.join(buildDir, 'bin', 'Release', binaryName),
    path.join(buildDir, 'bin', binaryName),
    path.join(buildDir, 'Release', binaryName),
    path.join(buildDir, binaryName),
  ];

  for (const candidate of preferredCandidates) {
    if (await fileExists(candidate)) {
      return candidate;
    }
  }

  const recursiveMatch = await findFileRecursive(buildDir, binaryName);
  if (recursiveMatch) {
    return recursiveMatch;
  }

  throw new Error(`Could not locate built "${binaryName}" inside ${buildDir}.`);
}

/**
 * Atomically installs a binary to its final destination path.
 * @param {string} sourcePath
 * @param {string} destinationPath
 * @param {boolean} isWindows
 */
async function installBinaryAtomically(sourcePath, destinationPath, isWindows) {
  await mkdir(path.dirname(destinationPath), { recursive: true });
  const tempDest = `${destinationPath}.tmp-${process.pid}-${Date.now()}`;

  try {
    await copyFile(sourcePath, tempDest);
    if (!isWindows) {
      await chmod(tempDest, 0o755);
    }
    await rename(tempDest, destinationPath);
  } catch (error) {
    await rm(tempDest, { force: true });
    throw error;
  }
}

/**
 * Downloads, builds, and installs a static whisper-cli binary.
 * @param {string} target
 * @param {string} version
 * @param {{ outputPath: string, binaryName: string, isWindows: boolean }} binaryInfo
 */
async function buildWhisperSidecar(target, version, binaryInfo) {
  assertHostCanBuildTarget(target);

  if (!hasCommand('cmake')) {
    throw new Error('CMake is required to build whisper.cpp, but "cmake" was not found in PATH.');
  }

  const downloadUrl =
    process.env.WHISPER_SOURCE_URL ||
    `https://github.com/ggml-org/whisper.cpp/archive/refs/tags/${version}.tar.gz`;
  const tempDir = await mkdtemp(path.join(os.tmpdir(), 'whisper-cpp-build-'));

  try {
    const archivePath = path.join(tempDir, `whisper-cpp-${version}.tar.gz`);
    const extractDir = path.join(tempDir, 'src');
    const buildDir = path.join(tempDir, 'build');
    await mkdir(extractDir, { recursive: true });

    await downloadFile(downloadUrl, archivePath);
    console.log(`Extracting whisper.cpp ${version}...`);
    runCommand(getTarCommand(), ['-xzf', archivePath, '-C', extractDir]);

    const sourceDir = await locateSourceDir(extractDir);
    const configureArgs = buildCmakeConfigureArgs(target, sourceDir, buildDir);

    console.log(`Configuring CMake for ${target}...`);
    runCommand('cmake', configureArgs);

    const jobs = String(Math.max(1, os.cpus().length));
    console.log(`Building static whisper-cli (${jobs} parallel jobs)...`);
    runCommand('cmake', [
      '--build',
      buildDir,
      '--target',
      'whisper-cli',
      '--config',
      'Release',
      '--parallel',
      jobs,
    ]);

    const builtBinary = await locateBuiltBinary(buildDir, binaryInfo.binaryName);
    await installBinaryAtomically(builtBinary, binaryInfo.outputPath, binaryInfo.isWindows);
    console.log(`Installed ${formatDisplayPath(binaryInfo.outputPath)}`);
  } finally {
    await rm(tempDir, { recursive: true, force: true });
  }
}

/**
 * Creates a placeholder file for CI checks.
 * @param {{ outputPath: string, isWindows: boolean }} binaryInfo
 * @param {boolean} force
 */
async function writePlaceholder(binaryInfo, force) {
  await mkdir(path.dirname(binaryInfo.outputPath), { recursive: true });

  if ((await fileExists(binaryInfo.outputPath)) && !force) {
    throw new Error(
      `Refusing to overwrite existing binary file: ${formatDisplayPath(binaryInfo.outputPath)}. Pass --force to overwrite.`,
    );
  }

  const content = binaryInfo.isWindows
    ? '@echo off\r\necho Placeholder whisper-cli binary for CI checks only. 1>&2\r\nexit /b 1\r\n'
    : '#!/usr/bin/env sh\necho "Placeholder whisper-cli binary for CI checks only." >&2\nexit 1\n';

  await writeFile(binaryInfo.outputPath, content, 'utf8');
  if (!binaryInfo.isWindows) {
    await chmod(binaryInfo.outputPath, 0o755);
  }

  console.warn('WARNING: Created non-functional placeholder whisper-cli file for CI checks only.');
  console.warn(`  - ${formatDisplayPath(binaryInfo.outputPath)}`);
  console.warn('WARNING: Do NOT ship placeholder files in release builds.');
}

/**
 * Verifies the built binary exists, is non-empty, and (on matching host OS/arch) runs
 * cleanly in complete isolation with zero sibling DLLs/shared libraries.
 * @param {string} target
 * @param {{ outputPath: string, binaryName: string, isWindows: boolean }} binaryInfo
 */
async function verifySidecar(target, binaryInfo) {
  if (!(await fileExists(binaryInfo.outputPath))) {
    throw new Error(`Missing binary: ${formatDisplayPath(binaryInfo.outputPath)}`);
  }

  const info = await stat(binaryInfo.outputPath);
  if (!info.isFile() || info.size === 0) {
    throw new Error(`Invalid or empty binary: ${formatDisplayPath(binaryInfo.outputPath)}`);
  }

  const sizeMb = (info.size / (1024 * 1024)).toFixed(2);
  let hostTarget = '';
  try {
    hostTarget = detectHostTarget();
  } catch (error) {
    console.warn(
      `Unable to detect host target for execution check (${error instanceof Error ? error.message : String(error)}).`,
    );
  }

  if (hostTarget !== target) {
    console.log(
      `Verified binary exists for cross-target "${target}" (${sizeMb} MB; runtime --help check skipped on host "${hostTarget || `${process.platform}/${process.arch}`}").`,
    );
    return;
  }

  const isolatedDir = await mkdtemp(path.join(os.tmpdir(), 'whisper-cli-standalone-'));
  try {
    const isolatedBinary = path.join(isolatedDir, binaryInfo.binaryName);
    await copyFile(binaryInfo.outputPath, isolatedBinary);
    if (!binaryInfo.isWindows) {
      await chmod(isolatedBinary, 0o755);
    }

    const result = spawnSync(isolatedBinary, ['--help'], {
      cwd: isolatedDir,
      encoding: 'utf8',
      timeout: 15_000,
    });

    if (result.error) {
      throw new Error(
        `Failed to execute isolated ${binaryInfo.binaryName}: ${result.error.message}`,
      );
    }
    if (result.status !== 0) {
      throw new Error(
        `Standalone verification FAILED: ${binaryInfo.binaryName} --help exited with status ${result.status}.\n${result.stderr || result.stdout || ''}`,
      );
    }

    const output = `${result.stdout || ''}\n${result.stderr || ''}`;
    if (!/usage:/i.test(output)) {
      throw new Error(
        `Standalone verification FAILED: unexpected --help output from ${binaryInfo.binaryName}.`,
      );
    }

    console.log(
      `Verified standalone whisper-cli (${target}, ${sizeMb} MB): executed --help cleanly in isolated temp directory.`,
    );
  } finally {
    await rm(isolatedDir, { recursive: true, force: true });
  }
}

async function main() {
  const options = parseArgs(process.argv.slice(2));
  if (options.help) {
    printUsage();
    return;
  }

  const binaryInfo = getBinaryInfo(options.target, options.out);

  if (options.placeholder) {
    await writePlaceholder(binaryInfo, options.force);
    return;
  }

  if ((await fileExists(binaryInfo.outputPath)) && !options.force) {
    console.log(
      `whisper-cli binary for "${options.target}" already exists at ${formatDisplayPath(binaryInfo.outputPath)} (pass --force to rebuild).`,
    );
  } else {
    await buildWhisperSidecar(options.target, options.version, binaryInfo);
  }

  await verifySidecar(options.target, binaryInfo);
}

main().catch((error) => {
  const message = error instanceof Error ? error.message : String(error);
  console.error(`Error: ${message}`);
  process.exitCode = 1;
});
