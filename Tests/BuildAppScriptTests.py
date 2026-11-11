import os
from pathlib import Path
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / 'Tools/build-app.sh'


class BuildAppScriptTests(unittest.TestCase):
    def configure_arguments(self, options):
        with tempfile.TemporaryDirectory(prefix='hearlo-build-script-') as temporary:
            root = Path(temporary)
            binary = root/'bin'
            binary.mkdir()
            arguments = root/'arguments'
            cmake = binary/'cmake'
            cmake.write_text('#!/bin/sh\nprintf "%s\\0" "$@" > "$HEARLO_TEST_ARGUMENTS"\nexit 47\n')
            cmake.chmod(0o755)
            environment = dict(os.environ)
            for name in ['HEARLO_ACOUSTIC_MODEL_KIND', 'HEARLO_KNF_ROOT']:
                environment.pop(name, None)
            environment.update({
                'PATH': str(binary)+os.pathsep+environment.get('PATH', ''),
                'HEARLO_SIGNING_IDENTITY': 'synthetic-test-identity-not-used-for-signing',
                'HEARLO_BUILD_DIR': str(root/'test build'),
                'HEARLO_TEST_ARGUMENTS': str(arguments),
                **options,
            })
            # Stop at configuration: no real build, tests, signing or app writes.
            result = subprocess.run(['/bin/bash', str(SCRIPT)], env=environment,
                                    capture_output=True, text=True, timeout=5)
            self.assertEqual(result.returncode, 47, result.stderr)
            return arguments.read_bytes().decode().rstrip('\0').split('\0')

    def test_default_reaches_cmake_with_no_backend_override(self):
        args = self.configure_arguments({})
        self.assertIn('-DHEARLO_BUILD_APP=ON', args)
        self.assertFalse(any(a.startswith('-DHEARLO_ACOUSTIC_MODEL_KIND=') for a in args))
        self.assertFalse(any(a.startswith('-DHEARLO_KNF_ROOT=') for a in args))
        self.assertTrue(args[args.index('-B')+1].endswith('/test build'))

    def test_chinese_backend_and_dependency_path_preserve_spaces(self):
        args = self.configure_arguments({
            'HEARLO_ACOUSTIC_MODEL_KIND': 'mfa-linear',
            'HEARLO_KNF_ROOT': '/synthetic dependency/knf',
        })
        self.assertIn('-DHEARLO_ACOUSTIC_MODEL_KIND=mfa-linear', args)
        self.assertIn('-DHEARLO_KNF_ROOT=/synthetic dependency/knf', args)

    def test_dependency_override_preserves_cached_backend(self):
        args = self.configure_arguments({'HEARLO_KNF_ROOT': '/synthetic/knf'})
        self.assertIn('-DHEARLO_KNF_ROOT=/synthetic/knf', args)
        self.assertFalse(any(a.startswith('-DHEARLO_ACOUSTIC_MODEL_KIND=') for a in args))


if __name__ == '__main__':
    unittest.main()
