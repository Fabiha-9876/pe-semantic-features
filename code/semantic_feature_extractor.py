"""
Semantic PE Header Feature Extractor

Extracts 60 security-semantic features from PE files using LIEF library.
Features are organized by security purpose, not random selection.

Author: Thesis Implementation
"""

import lief
import logging
import math
import os
from typing import Dict, Any, Optional
from collections import Counter

from feature_categories import (
    ALL_FEATURES, SUSPICIOUS_IMPORTS, NETWORK_IMPORTS,
    CRYPTO_IMPORTS, REGISTRY_IMPORTS, PROCESS_IMPORTS,
    STANDARD_SECTIONS
)

# Disable LIEF logging for speed
lief.logging.disable()


def calculate_entropy(data: bytes) -> float:
    """Calculate Shannon entropy of byte data (0-8 scale)."""
    if not data:
        return 0.0

    counter = Counter(data)
    length = len(data)
    entropy = 0.0

    for count in counter.values():
        if count > 0:
            freq = count / length
            entropy -= freq * math.log2(freq)

    return entropy


def calculate_file_entropy(filepath: str) -> float:
    """Calculate entropy of entire file."""
    try:
        with open(filepath, 'rb') as f:
            data = f.read()
        return calculate_entropy(data)
    except (IOError, OSError):
        return 0.0


class SemanticFeatureExtractor:
    """
    Extract 60 semantic PE header features organized by security categories:
    1. Structure Integrity (8 features)
    2. Execution Context (6 features)
    3. Memory Layout (10 features)
    4. Security Posture (8 features)
    5. Code Characteristics (12 features)
    6. Resource/Import Features (8 features)
    7. Anomaly Indicators (8 features)
    """

    def __init__(self):
        self.pe: Optional[lief.PE.Binary] = None
        self.filepath: str = ""
        self.filesize: int = 0
        self._standard_sections_lower = {s.lower() for s in STANDARD_SECTIONS}

    def extract(self, filepath: str) -> Dict[str, Any]:
        """
        Extract all 60 semantic features from a PE file.

        Args:
            filepath: Path to PE file

        Returns:
            Dictionary with 60 features (or None values if extraction fails)
        """
        self.filepath = filepath
        self.filesize = os.path.getsize(filepath) if os.path.exists(filepath) else 0

        # Initialize all features to None
        features = {name: None for name in ALL_FEATURES}
        features['filepath'] = filepath
        features['filename'] = os.path.basename(filepath)
        features['filesize'] = self.filesize

        # Try to parse PE file
        try:
            self.pe = lief.PE.parse(filepath)
            if self.pe is None:
                features['parse_error'] = "Not a valid PE file"
                return features
        except Exception as e:
            features['parse_error'] = str(e)
            return features

        features['parse_error'] = None

        # Extract features by category
        self._extract_structure_integrity(features)
        self._extract_execution_context(features)
        self._extract_memory_layout(features)
        self._extract_security_posture(features)
        self._extract_code_characteristics(features)
        self._extract_resource_import(features)
        self._extract_anomaly_indicators(features)

        return features

    def _extract_structure_integrity(self, features: Dict[str, Any]) -> None:
        """Category 1: Structure Integrity Features (8 features)"""
        try:
            # DOS Header validation
            dos_header = self.pe.dos_header
            features['dos_header_valid'] = dos_header.magic == 0x5A4D  # MZ

            # PE Signature validation
            header = self.pe.header
            features['pe_signature_valid'] = True  # LIEF validates on parse

            # Optional header magic (PE32 vs PE32+)
            opt = self.pe.optional_header
            features['optional_header_magic'] = opt.magic.value if opt else 0

            # File header info
            features['number_of_sections'] = header.numberof_sections
            features['size_of_optional_header'] = header.sizeof_optional_header
            features['timestamp'] = header.time_date_stamps

            # Checksum validation
            computed_checksum = self.pe.compute_checksum() if hasattr(self.pe, 'compute_checksum') else 0
            features['checksum_valid'] = (opt.checksum == computed_checksum) if opt else False

            # Header size ratio
            if self.filesize > 0 and opt:
                features['header_size_ratio'] = opt.sizeof_headers / self.filesize
            else:
                features['header_size_ratio'] = 0.0

        except (AttributeError, TypeError, ValueError, ZeroDivisionError) as e:
            logging.debug("Structure integrity extraction failed: %s", e)

    def _extract_execution_context(self, features: Dict[str, Any]) -> None:
        """Category 2: Execution Context Features (6 features)"""
        try:
            header = self.pe.header
            opt = self.pe.optional_header

            # Machine type (architecture)
            features['machine_type'] = header.machine.value if header else 0

            # Subsystem
            features['subsystem'] = opt.subsystem.value if opt else 0

            # Entry point
            features['entry_point'] = opt.addressof_entrypoint if opt else 0

            # Find which section contains entry point
            entry_rva = opt.addressof_entrypoint if opt else 0
            entry_section = -1
            for i, section in enumerate(self.pe.sections):
                section_start = section.virtual_address
                section_end = section_start + section.virtual_size
                if section_start <= entry_rva < section_end:
                    entry_section = i
                    break
            features['entry_point_section'] = entry_section

            # Is DLL (check PE header flag, fallback to filename extension)
            is_dll_flag = self.pe.is_dll if hasattr(self.pe, 'is_dll') else False
            is_dll_ext = self.filepath.lower().endswith('.dll') if self.filepath else False
            features['is_dll'] = is_dll_flag or is_dll_ext

            # Is driver (Native subsystem or specific characteristics)
            subsystem_val = opt.subsystem.value if opt else 0
            features['is_driver'] = subsystem_val == 1  # NATIVE subsystem

        except (AttributeError, TypeError, ValueError) as e:
            logging.debug("Execution context extraction failed: %s", e)

    def _extract_memory_layout(self, features: Dict[str, Any]) -> None:
        """Category 3: Memory Layout Features (10 features)"""
        try:
            opt = self.pe.optional_header

            features['image_base'] = opt.imagebase if opt else 0
            features['section_alignment'] = opt.section_alignment if opt else 0
            features['file_alignment'] = opt.file_alignment if opt else 0
            features['size_of_image'] = opt.sizeof_image if opt else 0
            features['size_of_headers'] = opt.sizeof_headers if opt else 0
            features['size_of_code'] = opt.sizeof_code if opt else 0
            features['size_of_initialized_data'] = opt.sizeof_initialized_data if opt else 0
            features['size_of_uninitialized_data'] = opt.sizeof_uninitialized_data if opt else 0
            features['base_of_code'] = opt.baseof_code if opt else 0

            # Alignment ratio
            file_align = opt.file_alignment if opt else 1
            section_align = opt.section_alignment if opt else 0
            features['alignment_ratio'] = section_align / file_align if file_align > 0 else 0.0

        except (AttributeError, TypeError, ValueError, ZeroDivisionError) as e:
            logging.debug("Memory layout extraction failed: %s", e)

    def _extract_security_posture(self, features: Dict[str, Any]) -> None:
        """Category 4: Security Posture Features (8 features)"""
        try:
            opt = self.pe.optional_header

            if opt:
                dll_chars = opt.dll_characteristics
                dll_chars_int = int(opt.dll_characteristics)

                # Check individual security features
                # DYNAMIC_BASE = 0x0040 (ASLR)
                features['has_aslr'] = bool(dll_chars_int & 0x0040)

                # NX_COMPAT = 0x0100 (DEP)
                features['has_dep'] = bool(dll_chars_int & 0x0100)

                # NO_SEH = 0x0400 (inverted - we want SEH present)
                features['has_seh'] = not bool(dll_chars_int & 0x0400)

                # GUARD_CF = 0x4000 (Control Flow Guard)
                features['has_cfg'] = bool(dll_chars_int & 0x4000)

                # Check for authenticode signature
                features['has_authenticode'] = self.pe.has_signature if hasattr(self.pe, 'has_signature') else False

                # FORCE_INTEGRITY = 0x0080
                features['has_force_integrity'] = bool(dll_chars_int & 0x0080)

                # Security score (count of enabled protections)
                security_score = sum([
                    features['has_aslr'],
                    features['has_dep'],
                    features['has_seh'],
                    features['has_cfg'],
                    features['has_authenticode'],
                    features['has_force_integrity'],
                ])
                features['security_score'] = security_score

                # Raw DLL characteristics for ML
                features['dll_characteristics_raw'] = dll_chars_int
            else:
                features['has_aslr'] = False
                features['has_dep'] = False
                features['has_seh'] = False
                features['has_cfg'] = False
                features['has_authenticode'] = False
                features['has_force_integrity'] = False
                features['security_score'] = 0
                features['dll_characteristics_raw'] = 0

        except (AttributeError, TypeError, ValueError) as e:
            logging.debug("Security posture extraction failed: %s", e)

    def _extract_code_characteristics(self, features: Dict[str, Any]) -> None:
        """Category 5: Code Characteristics Features (12 features)"""
        try:
            # File entropy
            features['file_entropy'] = calculate_file_entropy(self.filepath)

            # Section-based analysis
            section_entropies = []
            code_entropy = 0.0
            data_entropy = 0.0
            resource_entropy = 0.0

            num_executable = 0
            num_writable = 0
            num_rwx = 0
            non_standard_names = 0

            for section in self.pe.sections:
                # Get section content and calculate entropy
                try:
                    content = bytes(section.content)
                    entropy = calculate_entropy(content)
                except (AttributeError, TypeError, ValueError):
                    entropy = 0.0
                section_entropies.append(entropy)

                # Section name - handle non-ASCII names
                try:
                    name = section.name.rstrip('\x00').lower()
                except (AttributeError, UnicodeDecodeError):
                    name = ""  # Non-standard name (likely packed/obfuscated)

                # Identify specific sections
                if name in ['.text', 'code', '.code']:
                    code_entropy = entropy
                elif name in ['.data', 'data']:
                    data_entropy = entropy
                elif name in ['.rsrc', '.resource']:
                    resource_entropy = entropy

                # Check section characteristics
                chars = section.characteristics
                is_executable = bool(chars & 0x20000000)  # IMAGE_SCN_MEM_EXECUTE
                is_writable = bool(chars & 0x80000000)    # IMAGE_SCN_MEM_WRITE

                if is_executable:
                    num_executable += 1
                if is_writable:
                    num_writable += 1
                if is_executable and is_writable:
                    num_rwx += 1

                # Check for non-standard section names
                if name and name not in self._standard_sections_lower:
                    non_standard_names += 1

            features['code_section_entropy'] = code_entropy
            features['data_section_entropy'] = data_entropy
            features['resource_entropy'] = resource_entropy

            if section_entropies:
                features['max_section_entropy'] = max(section_entropies)
                features['avg_section_entropy'] = sum(section_entropies) / len(section_entropies)

                # Variance calculation
                mean = features['avg_section_entropy']
                variance = sum((e - mean) ** 2 for e in section_entropies) / len(section_entropies)
                features['entropy_variance'] = variance

                # High entropy sections (> 7.0 suggests packing/encryption)
                features['num_high_entropy_sections'] = sum(1 for e in section_entropies if e > 7.0)
            else:
                features['max_section_entropy'] = 0.0
                features['avg_section_entropy'] = 0.0
                features['entropy_variance'] = 0.0
                features['num_high_entropy_sections'] = 0

            features['num_executable_sections'] = num_executable
            features['num_writable_sections'] = num_writable
            features['num_executable_writable'] = num_rwx
            features['section_name_anomaly'] = non_standard_names

            # Code to data ratio
            opt = self.pe.optional_header
            code_size = opt.sizeof_code if opt else 0
            data_size = opt.sizeof_initialized_data if opt else 1
            features['code_to_data_ratio'] = code_size / data_size if data_size > 0 else 0.0

        except (AttributeError, TypeError, ValueError, ZeroDivisionError) as e:
            logging.debug("Code characteristics extraction failed: %s", e)

    def _extract_resource_import(self, features: Dict[str, Any]) -> None:
        """Category 6: Resource/Import Features (8 features)"""
        try:
            total_imports = 0
            num_dlls = 0

            has_suspicious = False
            has_network = False
            has_crypto = False
            has_registry = False
            has_process = False

            # Process imports
            if self.pe.has_imports:
                for imp in self.pe.imports:
                    num_dlls += 1

                    for entry in imp.entries:
                        total_imports += 1
                        func_name = entry.name if entry.name else ""

                        # Check against suspicious categories
                        if func_name in SUSPICIOUS_IMPORTS:
                            has_suspicious = True
                        if func_name in NETWORK_IMPORTS:
                            has_network = True
                        if func_name in CRYPTO_IMPORTS:
                            has_crypto = True
                        if func_name in REGISTRY_IMPORTS:
                            has_registry = True
                        if func_name in PROCESS_IMPORTS:
                            has_process = True

            features['num_imports'] = total_imports
            features['num_import_dlls'] = num_dlls
            features['has_suspicious_imports'] = has_suspicious
            features['has_network_apis'] = has_network
            features['has_crypto_apis'] = has_crypto
            features['has_registry_apis'] = has_registry
            features['has_process_apis'] = has_process

            # Import density (imports per KB)
            features['import_density'] = (total_imports / self.filesize * 1000) if self.filesize > 0 else 0.0

        except Exception as e:
            features['num_imports'] = 0
            features['num_import_dlls'] = 0
            features['has_suspicious_imports'] = False
            features['has_network_apis'] = False
            features['has_crypto_apis'] = False
            features['has_registry_apis'] = False
            features['has_process_apis'] = False
            features['import_density'] = 0.0

    def _extract_anomaly_indicators(self, features: Dict[str, Any]) -> None:
        """Category 7: Anomaly Indicator Features (8 features)"""
        try:
            opt = self.pe.optional_header

            # Overlay detection (data after PE structure)
            if opt:
                # Calculate expected end of PE
                last_section = None
                max_offset = 0
                for section in self.pe.sections:
                    section_end = section.pointerto_raw_data + section.sizeof_raw_data
                    if section_end > max_offset:
                        max_offset = section_end
                        last_section = section

                overlay_size = self.filesize - max_offset if self.filesize > max_offset else 0
                features['has_overlay'] = overlay_size > 0
                features['overlay_size'] = overlay_size
            else:
                features['has_overlay'] = False
                features['overlay_size'] = 0

            # Data directories
            features['has_tls'] = self.pe.has_tls if hasattr(self.pe, 'has_tls') else False
            features['has_debug'] = self.pe.has_debug if hasattr(self.pe, 'has_debug') else False
            features['has_relocations'] = self.pe.has_relocations if hasattr(self.pe, 'has_relocations') else False

            # Entry point in last section (common packer indicator)
            sections = list(self.pe.sections)
            if sections and opt:
                entry_rva = opt.addressof_entrypoint
                last_section = sections[-1]
                section_start = last_section.virtual_address
                section_end = section_start + last_section.virtual_size
                features['entry_point_in_last_section'] = section_start <= entry_rva < section_end
            else:
                features['entry_point_in_last_section'] = False

            # Suspicious section names count
            suspicious_names = 0
            suspicious_patterns = ['upx', 'aspack', 'petite', 'mpress', 'nspack',
                                   'fsg', 'wwpack', 'themida', 'enigma', 'vmprotect']

            for section in self.pe.sections:
                try:
                    name = section.name.rstrip('\x00').lower()
                except (AttributeError, UnicodeDecodeError):
                    name = ""
                for pattern in suspicious_patterns:
                    if pattern in name:
                        suspicious_names += 1
                        break

            features['suspicious_section_count'] = suspicious_names

            # Resource entropy is already set in code_characteristics
            # Just ensure it's set if not already
            if features.get('resource_entropy') is None:
                features['resource_entropy'] = 0.0

        except (AttributeError, TypeError, ValueError) as e:
            logging.debug("Anomaly indicators extraction failed: %s", e)


def extract_features(filepath: str) -> Dict[str, Any]:
    """
    Convenience function to extract features from a single file.

    Args:
        filepath: Path to PE file

    Returns:
        Dictionary with 60+ features
    """
    extractor = SemanticFeatureExtractor()
    return extractor.extract(filepath)


if __name__ == "__main__":
    import sys
    import json

    if len(sys.argv) < 2:
        print("Usage: python semantic_feature_extractor.py <pe_file>")
        sys.exit(1)

    filepath = sys.argv[1]
    features = extract_features(filepath)

    print(json.dumps(features, indent=2, default=str))
