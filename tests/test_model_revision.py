"""Revision provenance without importing a real model/GPU backend."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import Mock, patch
from agents.model_loader import _snapshot_revision, load_model, resolved_revisions
from test_llm_engine import engine

SHA='a'*40
OTHER='b'*40


class RevisionTests(unittest.TestCase):
    def objects(self, primary=None, fallback=SHA, token=SHA):
        return (SimpleNamespace(init_kwargs={'_commit_hash':token},_finqa_resolved_revision=token),
                SimpleNamespace(config=SimpleNamespace(_commit_hash=primary),_finqa_resolved_revision=fallback))

    def test_primary_and_fallback_metadata(self):
        for primary in (SHA,None):
            e,_,_,_=engine()
            e.tokenizer,e.model=self.objects(primary)
            e.requested_revision='main'
            data=e.metadata()
            self.assertEqual((data['model_revision'],data['tokenizer_revision']),(SHA,SHA))
            self.assertEqual(data['requested_revision'],'main')

    def test_missing_invalid_and_conflicting_revisions_fail(self):
        for primary,fallback,token in ((None,None,SHA),('main',SHA,SHA),(None,'abc',SHA),
                                       (SHA,OTHER,SHA),(SHA,SHA,OTHER),(SHA,SHA,None)):
            with self.subTest(primary=primary,fallback=fallback,token=token),self.assertRaises(ValueError):
                resolved_revisions(*self.objects(primary,fallback,token))

    def test_snapshot_cache_hit_never_requests_network(self):
        cache=Mock(return_value=f'/cache/models--Qwen--Qwen2.5-7B-Instruct/snapshots/{SHA}/config.json')
        with patch.dict(sys.modules,{'transformers.utils.hub':SimpleNamespace(cached_file=cache)}), \
                patch.object(Path,'is_file',return_value=True):
            self.assertEqual(_snapshot_revision('config.json','main',local_files_only=False),SHA)
        cache.assert_called_once()
        self.assertTrue(cache.call_args.kwargs['local_files_only'])

    def test_snapshot_failures_and_requested_sha_mismatch(self):
        for path in (None,'/cache/snapshots/main/config.json',f'/cache/blobs/{SHA}',f'/cache/snapshots/{OTHER}/config.json'):
            with patch.dict(sys.modules,{'transformers.utils.hub':SimpleNamespace(cached_file=Mock(return_value=path))}), \
                    patch.object(Path,'is_file',return_value=True),self.assertRaises(ValueError):
                _snapshot_revision('config.json',SHA,local_files_only=True)
        cache=Mock(side_effect=OSError('not cached'))
        with patch.dict(sys.modules,{'transformers.utils.hub':SimpleNamespace(cached_file=cache)}), self.assertRaises(OSError):
            _snapshot_revision('config.json','main',local_files_only=True)
        self.assertEqual(cache.call_count,1)

    def test_both_loads_pinned_and_fallback_validated(self):
        tokenizer=SimpleNamespace(init_kwargs={})
        model=SimpleNamespace(config=SimpleNamespace(_commit_hash=None),eval=Mock())
        tf=SimpleNamespace(BitsAndBytesConfig=Mock(),AutoTokenizer=SimpleNamespace(from_pretrained=Mock(return_value=tokenizer)),
                           AutoModelForCausalLM=SimpleNamespace(from_pretrained=Mock(return_value=model)))
        cache=Mock(side_effect=lambda repo,name,**kw:f'/cache/snapshots/{SHA}/{name}')
        with patch.dict(sys.modules,{'torch':SimpleNamespace(float16='fp16'),'transformers':tf,
                                     'transformers.utils.hub':SimpleNamespace(cached_file=cache)}), \
                patch.object(Path,'is_file',return_value=True):
            self.assertEqual(load_model(revision='main'),(tokenizer,model))
        self.assertEqual(tf.AutoTokenizer.from_pretrained.call_args.kwargs['revision'],SHA)
        self.assertEqual(tf.AutoModelForCausalLM.from_pretrained.call_args.kwargs['revision'],SHA)
        self.assertTrue(all(c.kwargs['local_files_only'] for c in cache.call_args_list))
        self.assertEqual(resolved_revisions(tokenizer,model),(SHA,SHA))

    def test_loader_rejects_token_mismatch_before_model_load(self):
        tf=SimpleNamespace(BitsAndBytesConfig=Mock(),AutoTokenizer=SimpleNamespace(from_pretrained=Mock(return_value=SimpleNamespace(init_kwargs={'_commit_hash':OTHER}))),
                           AutoModelForCausalLM=SimpleNamespace(from_pretrained=Mock()))
        with patch.dict(sys.modules,{'torch':SimpleNamespace(float16='fp16'),'transformers':tf}), \
                patch('agents.model_loader._snapshot_revision',return_value=SHA), self.assertRaises(ValueError):
            load_model(revision='main')
        tf.AutoModelForCausalLM.from_pretrained.assert_not_called()


if __name__=='__main__':unittest.main()
