"""
PE Header Feature Categories - Semantic Feature Taxonomy

This module defines the 60 semantic features organized by security purpose.
Each category addresses a specific aspect of malware detection.
"""

# Category 1: Structure Integrity (8 features)
# Purpose: Detect malformed/packed/obfuscated PE files
STRUCTURE_INTEGRITY_FEATURES = [
    "dos_header_valid",        # MZ signature present
    "pe_signature_valid",      # PE\0\0 signature valid
    "optional_header_magic",   # PE32 vs PE32+ (32 vs 64 bit)
    "number_of_sections",      # Section count (unusual = suspicious)
    "size_of_optional_header", # Header size anomaly detection
    "timestamp",               # Compilation time (future = suspicious)
    "checksum_valid",          # Checksum matches computed
    "header_size_ratio",       # headers_size / file_size
]

# Category 2: Execution Context (6 features)
# Purpose: Understand how the malware will execute
EXECUTION_CONTEXT_FEATURES = [
    "machine_type",            # Target architecture (x86/x64/ARM)
    "subsystem",               # GUI/Console/Driver/Native
    "entry_point",             # Code entry location
    "entry_point_section",     # Which section contains entry point
    "is_dll",                  # DLL vs EXE
    "is_driver",               # Kernel-mode driver
]

# Category 3: Memory Layout (10 features)
# Purpose: Detect memory manipulation techniques
MEMORY_LAYOUT_FEATURES = [
    "image_base",              # Preferred load address
    "section_alignment",       # Memory page alignment
    "file_alignment",          # File alignment
    "size_of_image",           # Total memory footprint
    "size_of_headers",         # Headers size
    "size_of_code",            # Code section size
    "size_of_initialized_data",    # Data size
    "size_of_uninitialized_data",  # BSS size
    "base_of_code",            # Code section base
    "alignment_ratio",         # section_alignment / file_alignment
]

# Category 4: Security Posture (8 features)
# Purpose: Check security mitigations (malware often disables these)
SECURITY_POSTURE_FEATURES = [
    "has_aslr",                # Address randomization enabled
    "has_dep",                 # Data execution prevention
    "has_seh",                 # Exception handling
    "has_cfg",                 # Control flow guard
    "has_authenticode",        # Code signing
    "has_force_integrity",     # Integrity check required
    "security_score",          # Count of enabled protections
    "dll_characteristics_raw", # Raw flags for ML
]

# Category 5: Code Characteristics (12 features)
# Purpose: Identify code anomalies (packing, encryption, obfuscation)
CODE_CHARACTERISTICS_FEATURES = [
    "file_entropy",            # Overall file randomness (high = packed/encrypted)
    "code_section_entropy",    # .text section entropy
    "data_section_entropy",    # .data section entropy
    "max_section_entropy",     # Highest section entropy
    "avg_section_entropy",     # Average entropy across sections
    "entropy_variance",        # Entropy consistency
    "num_high_entropy_sections",   # Sections with entropy > 7.0
    "num_executable_sections", # Sections with execute flag
    "num_writable_sections",   # Sections with write flag
    "num_executable_writable", # RWX sections (very suspicious)
    "section_name_anomaly",    # Non-standard section names
    "code_to_data_ratio",      # size_of_code / size_of_data
]

# Category 6: Resource/Import Features (8 features)
# Purpose: Understand malware capabilities
RESOURCE_IMPORT_FEATURES = [
    "num_imports",             # Total imported functions
    "num_import_dlls",         # Number of DLLs
    "has_suspicious_imports",  # CreateRemoteThread, VirtualAllocEx, etc.
    "has_network_apis",        # socket, connect, send, recv
    "has_crypto_apis",         # CryptEncrypt, CryptDecrypt
    "has_registry_apis",       # RegSetValue, RegCreateKey
    "has_process_apis",        # CreateProcess, OpenProcess
    "import_density",          # imports / file_size
]

# Category 7: Anomaly Indicators (8 features)
# Purpose: Direct malware indicators
ANOMALY_INDICATOR_FEATURES = [
    "has_overlay",             # Data after PE structure
    "overlay_size",            # Size of overlay data
    "has_tls",                 # Thread local storage (often malicious)
    "has_debug",               # Debug info present
    "has_relocations",         # Relocation table
    "entry_point_in_last_section",  # Entry in last section (packer indicator)
    "suspicious_section_count",     # Sections with suspicious names
    "resource_entropy",        # Resource section entropy
]

# All features combined (60 total)
ALL_FEATURES = (
    STRUCTURE_INTEGRITY_FEATURES +
    EXECUTION_CONTEXT_FEATURES +
    MEMORY_LAYOUT_FEATURES +
    SECURITY_POSTURE_FEATURES +
    CODE_CHARACTERISTICS_FEATURES +
    RESOURCE_IMPORT_FEATURES +
    ANOMALY_INDICATOR_FEATURES
)

# Suspicious import function patterns
SUSPICIOUS_IMPORTS = {
    "CreateRemoteThread", "VirtualAllocEx", "WriteProcessMemory",
    "ReadProcessMemory", "NtCreateThreadEx", "RtlCreateUserThread",
    "QueueUserAPC", "SetWindowsHookEx", "CreateToolhelp32Snapshot",
    "Process32First", "Process32Next", "OpenProcess", "VirtualProtect",
    "VirtualProtectEx", "NtUnmapViewOfSection", "SetThreadContext",
    "GetThreadContext", "ResumeThread", "SuspendThread",
}

NETWORK_IMPORTS = {
    "socket", "connect", "send", "recv", "bind", "listen", "accept",
    "WSAStartup", "WSASocket", "WSASend", "WSARecv", "gethostbyname",
    "getaddrinfo", "InternetOpen", "InternetConnect", "InternetReadFile",
    "HttpOpenRequest", "HttpSendRequest", "URLDownloadToFile",
    "WinHttpOpen", "WinHttpConnect", "WinHttpSendRequest",
}

CRYPTO_IMPORTS = {
    "CryptEncrypt", "CryptDecrypt", "CryptCreateHash", "CryptHashData",
    "CryptDeriveKey", "CryptGenKey", "CryptAcquireContext",
    "BCryptEncrypt", "BCryptDecrypt", "BCryptCreateHash",
}

REGISTRY_IMPORTS = {
    "RegSetValue", "RegSetValueEx", "RegCreateKey", "RegCreateKeyEx",
    "RegOpenKey", "RegOpenKeyEx", "RegDeleteKey", "RegDeleteValue",
    "RegEnumKey", "RegEnumValue", "RegQueryValue", "RegQueryValueEx",
}

PROCESS_IMPORTS = {
    "CreateProcess", "CreateProcessA", "CreateProcessW",
    "OpenProcess", "TerminateProcess", "ExitProcess",
    "ShellExecute", "ShellExecuteA", "ShellExecuteW",
    "WinExec", "system", "popen",
}

# Standard section names (non-standard = suspicious)
STANDARD_SECTIONS = {
    ".text", ".data", ".rdata", ".bss", ".idata", ".edata",
    ".rsrc", ".reloc", ".tls", ".debug", ".pdata", ".xdata",
    "CODE", "DATA", ".code", ".rodata", ".init", ".fini",
}

# Feature descriptions for documentation
FEATURE_DESCRIPTIONS = {
    "dos_header_valid": "Boolean: MZ signature (0x5A4D) is present at file start",
    "pe_signature_valid": "Boolean: PE\\0\\0 signature is present",
    "optional_header_magic": "Integer: 0x10b=PE32, 0x20b=PE32+",
    "number_of_sections": "Integer: Count of PE sections",
    "size_of_optional_header": "Integer: Size of optional header in bytes",
    "timestamp": "Integer: Unix timestamp of compilation",
    "checksum_valid": "Boolean: File checksum matches computed",
    "header_size_ratio": "Float: headers_size / total_file_size",
    "machine_type": "Integer: Target architecture code",
    "subsystem": "Integer: Windows subsystem type",
    "entry_point": "Integer: RVA of entry point",
    "entry_point_section": "Integer: Section index containing entry point",
    "is_dll": "Boolean: File is a DLL",
    "is_driver": "Boolean: File is a kernel driver",
    "image_base": "Integer: Preferred load address",
    "section_alignment": "Integer: Memory section alignment",
    "file_alignment": "Integer: File section alignment",
    "size_of_image": "Integer: Total size in memory",
    "size_of_headers": "Integer: Size of all headers",
    "size_of_code": "Integer: Size of code sections",
    "size_of_initialized_data": "Integer: Size of initialized data",
    "size_of_uninitialized_data": "Integer: Size of uninitialized data",
    "base_of_code": "Integer: RVA of code section",
    "alignment_ratio": "Float: section_alignment / file_alignment",
    "has_aslr": "Boolean: ASLR enabled (DYNAMIC_BASE)",
    "has_dep": "Boolean: DEP enabled (NX_COMPAT)",
    "has_seh": "Boolean: SEH enabled (not NO_SEH)",
    "has_cfg": "Boolean: Control Flow Guard enabled",
    "has_authenticode": "Boolean: Authenticode signed",
    "has_force_integrity": "Boolean: Force integrity check",
    "security_score": "Integer: Count of security features enabled (0-6)",
    "dll_characteristics_raw": "Integer: Raw DLL characteristics flags",
    "file_entropy": "Float: Shannon entropy of entire file (0-8)",
    "code_section_entropy": "Float: Entropy of .text section",
    "data_section_entropy": "Float: Entropy of .data section",
    "max_section_entropy": "Float: Maximum section entropy",
    "avg_section_entropy": "Float: Average entropy across sections",
    "entropy_variance": "Float: Variance of section entropies",
    "num_high_entropy_sections": "Integer: Sections with entropy > 7.0",
    "num_executable_sections": "Integer: Sections with execute permission",
    "num_writable_sections": "Integer: Sections with write permission",
    "num_executable_writable": "Integer: Sections with both RWX",
    "section_name_anomaly": "Integer: Count of non-standard section names",
    "code_to_data_ratio": "Float: size_of_code / size_of_data",
    "num_imports": "Integer: Total number of imported functions",
    "num_import_dlls": "Integer: Number of imported DLLs",
    "has_suspicious_imports": "Boolean: Contains suspicious API imports",
    "has_network_apis": "Boolean: Contains network-related imports",
    "has_crypto_apis": "Boolean: Contains cryptographic imports",
    "has_registry_apis": "Boolean: Contains registry manipulation imports",
    "has_process_apis": "Boolean: Contains process manipulation imports",
    "import_density": "Float: num_imports / file_size * 1000",
    "has_overlay": "Boolean: Data exists after PE structure",
    "overlay_size": "Integer: Size of overlay data in bytes",
    "has_tls": "Boolean: TLS directory present",
    "has_debug": "Boolean: Debug directory present",
    "has_relocations": "Boolean: Relocation table present",
    "entry_point_in_last_section": "Boolean: Entry point in last section",
    "suspicious_section_count": "Integer: Sections with suspicious names",
    "resource_entropy": "Float: Entropy of resource section",
}
