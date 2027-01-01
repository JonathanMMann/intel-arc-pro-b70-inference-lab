"""CPU-only launch checks; no GPU servers or gateway processes are changed."""
import contextlib
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
import manage
from primary_endpoint import install_key, launch_settings, read_primary


class PrimaryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)/'workspace'
        self.root.mkdir()
        self.config = self.root.parent/'bonsai/bonsai-rtx3080/litellm-gateway.yaml'
        self.config.parent.mkdir(parents=True)
        self.write_config()

    def write_config(self, base='http://127.0.0.1:8000/v1', key='fixture-backend-key', model='openai/qwen4-xenithium'):
        self.config.write_text(json.dumps({'model_list': [
            {'model_name': 'primary', 'litellm_params': {'api_base': base, 'api_key': key, 'model': model}},
            {'model_name': 'fast', 'litellm_params': {'api_base': 'http://127.0.0.1:8098/v1'}}]}))

    def test_reads_existing_contract_without_writing_gateway(self):
        before = self.config.read_bytes()
        primary = read_primary(self.root)
        self.assertEqual((primary.port, primary.model, primary.key), (8000, 'qwen4-xenithium', 'fixture-backend-key'))
        self.assertNotIn(primary.key, repr(primary))
        self.assertNotIn(primary.key, json.dumps(primary.metadata()))
        self.assertEqual(before, self.config.read_bytes())

    def test_missing_optional_config_keeps_standalone(self):
        self.config.unlink()
        self.assertIsNone(read_primary(self.root))
        with self.assertRaises(ValueError):
            read_primary(self.root, self.config)

    def test_isolated_is_explicit_and_conflicts_are_rejected(self):
        self.assertIsNone(read_primary(self.root, isolated=True))
        with self.assertRaises(ValueError):
            read_primary(self.root, self.config, isolated=True)

    def test_environment_credentials_and_missing_value(self):
        self.write_config(key='os.environ/TEST_PRIMARY_BACKEND_KEY')
        with patch.dict(os.environ, {'TEST_PRIMARY_BACKEND_KEY': 'environment-fixture'}):
            self.assertEqual(read_primary(self.root).key, 'environment-fixture')
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(ValueError):
            read_primary(self.root)

    def test_rejects_unsafe_or_ambiguous_contract_without_leaking_key(self):
        for base in ['http://0.0.0.0:8000/v1', 'https://127.0.0.1:8000/v1',
                     'http://127.0.0.1:8000/other', 'http://user:pass@127.0.0.1:8000/v1',
                     'http://127.0.0.1:8000/v1?token=hidden']:
            with self.subTest(base=base):
                self.write_config(base=base)
                with self.assertRaises(ValueError) as error:
                    read_primary(self.root)
                self.assertNotIn('fixture-backend-key', str(error.exception))
        self.write_config()
        data=json.loads(self.config.read_text())
        data['model_list'].append(data['model_list'][0])
        self.config.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            read_primary(self.root)

    def test_parser_errors_do_not_print_credential_lines(self):
        self.config.write_text('model_list: [\n api_key: fixture-backend-key\n this: [')
        with self.assertRaises(ValueError) as error:
            read_primary(self.root)
        self.assertNotIn('fixture-backend-key', str(error.exception))

    def test_private_atomic_key_install(self):
        path=self.root/'cache/model/api-key'
        install_key(path, 'first-fixture')
        install_key(path, 'second-fixture')
        self.assertEqual(path.read_text(), 'second-fixture\n')
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        self.assertEqual([p.name for p in path.parent.iterdir()], ['api-key'])

    def test_both_model_launches_bind_primary_and_keep_native_identity(self):
        for model, port, filename in [
            ('b70-nemo-exl3',8001,'nemo-optimized-cache4.json'),
            ('b70-nemo-exl3',8001,'nemo-daily-vision-2x256k-cache4.json'),
            ('b70-glimmer',8002,'glimmer-nt-original-512k-cache4-low.json')]:
            with self.subTest(model=model):
                profile=json.loads((Path(__file__).parent/'profiles'/filename).read_text())
                profile.update(runtime_files=[],initial_files=[],mounts=[])
                profile_path=self.root/(model+'.json')
                profile_path.write_text(json.dumps(profile))
                original=profile_path.read_bytes()
                config_before=self.config.read_bytes()
                calls=[]
                running=[False]
                def docker(*args, **kwargs):
                    calls.append(list(args))
                    if args[0]=='run': running[0]=True
                    return subprocess.CompletedProcess(args,0,'','')
                def inspect(name):
                    if name!=model or not running[0]: return None
                    return {'Id':'fixture-container','Image':'fixture-image',
                            'State':{'Running':True,'StartedAt':'fixture-time'},
                            'HostConfig':{'RestartPolicy':{'Name':'no'}},
                            'Args':profile['args'],'Path':'bash'}
                models={'data':[{'id':profile['model']}]}
                capabilities=profile.get('serving_requirements',{}).get('capabilities',{})
                def api_result(port,path,key):
                    return capabilities if path=='/v1/capabilities' else models
                original_stat=Path.stat
                def fake_stat(path,*args,**kwargs):
                    if str(path)=='/dev/dri/renderD128': return SimpleNamespace(st_gid=123)
                    return original_stat(path,*args,**kwargs)
                output=io.StringIO()
                with patch.object(manage,'ROOT',self.root), patch.object(manage,'docker',side_effect=docker), \
                     patch.object(manage,'inspect',side_effect=inspect), \
                     patch.object(manage,'api',side_effect=api_result) as api, \
                     patch.object(Path,'stat',fake_stat), \
                     patch.object(sys,'argv',['manage.py','start','--stop-daily','--profile',str(profile_path)]), \
                     contextlib.redirect_stdout(output):
                    manage.main()
                command=next(args for args in calls if args[0]=='run')
                bindings=[command[i+1] for i,arg in enumerate(command) if arg=='-p']
                self.assertEqual(bindings,[f'127.0.0.1:{port}:8000','127.0.0.1:8000:8000'])
                expected=list(profile['args'])
                if model=='b70-glimmer': expected+=['--model-alias','qwen4-xenithium']
                self.assertEqual(command[-len(expected):],expected)
                self.assertNotIn('fixture-backend-key', json.dumps(command)+output.getvalue())
                self.assertEqual((self.root/'cache'/model/'api-key').read_text(),'fixture-backend-key\n')
                self.assertEqual(api.call_args_list[-1].args,(8000,'/v1/models','fixture-backend-key'))
                self.assertEqual(config_before,self.config.read_bytes())
                self.assertEqual(original,profile_path.read_bytes())
                receipt=json.loads(output.getvalue())
                self.assertEqual(receipt['primary_endpoint']['request_model'],'qwen4-xenithium')
                self.assertEqual(receipt['models'],models)
                if capabilities:
                    self.assertEqual(receipt['capabilities'],capabilities)

    def test_vision_profile_reserves_two_full_contexts(self):
        profile=json.loads((Path(__file__).parent/'profiles/nemo-daily-vision-2x256k-cache4.json').read_text())
        manage.verify_serving_profile(profile)
        self.assertEqual(profile['serving_requirements']['shared_kv_pool_tokens'],524288)
        self.assertEqual(profile['serving_requirements']['capabilities'],
                         {'vision':True,'max_seq':262144,'max_concurrent':2})
        profile['environment'].pop('XE_NC_KV_POOL_TOKENS')
        with self.assertRaises(ValueError):
            manage.verify_serving_profile(profile)

    def test_declaring_vision_cannot_mask_text_only_startup(self):
        profile=json.loads((Path(__file__).parent/'profiles/nemo-daily-vision-2x256k-cache4.json').read_text())
        capabilities={'vision':True,'max_seq':262144,'max_concurrent':2}
        manage.verify_serving_capabilities(profile,capabilities)
        for field,value in [('vision',False),('max_seq',524288),('max_concurrent',1)]:
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                manage.verify_serving_capabilities(profile,{**capabilities,field:value})
        profile['args'][profile['args'].index('--vision')]='--no-vision'
        with self.assertRaises(ValueError):
            manage.verify_serving_profile(profile)

    def test_existing_alias_and_primary_port_are_not_duplicated(self):
        profile={'container':'b70-glimmer','port':8000,'model':'glimmer','auth':True,
                 'args':['--model-alias','other,qwen4-xenithium']}
        ports,arguments=launch_settings(profile,read_primary(self.root))
        self.assertEqual(ports,[8000])
        self.assertEqual(arguments,profile['args'])


if __name__=='__main__':
    unittest.main()
