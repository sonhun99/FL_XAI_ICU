import json
import unittest
from unittest.mock import patch
from revision.config import defaults, validate
from revision.io import ROOT
from revision.resources import plan
from run_revision import execute


class AdoptedCohortTests(unittest.TestCase):
    def test_defaults_have_exactly_three_complete_cohorts(self):
        for profile in ('smoke', 'full'):
            c = defaults(profile)
            self.assertEqual(c['datasets'], ['mimiciii', 'mimiciv', 'eicu'])
            self.assertEqual(c['cohort_variants'], {d: ['all'] for d in c['datasets']})

    def test_all_distributed_settings_use_complete_cohorts(self):
        for path in (ROOT / 'configs').glob('*.json'):
            c = json.loads(path.read_text(encoding='utf-8'))
            validate(c)
            self.assertTrue(all(v == ['all'] for v in c['cohort_variants'].values()), path)

    def test_legacy_subset_settings_fail_before_side_effects(self):
        c = defaults('smoke')
        c['cohort_variants']['mimiciii'] = ['all', 'retired_system_subset']
        with patch('run_revision.new_run') as output, patch('run_revision.extract') as sql:
            with self.assertRaisesRegex(ValueError, 'retired'):
                execute(c, 'all')
            output.assert_not_called()
            sql.assert_not_called()

    def test_unused_dataset_cannot_hide_a_retired_subset(self):
        c = defaults('smoke')
        c['datasets'] = ['mimiciv']
        c['cohort_variants']['mimiciii'] = ['retired_system_subset']
        with self.assertRaisesRegex(ValueError, 'retired'):
            validate(c)

    def test_full_study_has_fifteen_cohort_seed_pairs(self):
        c = defaults('full')
        pairs = [(d, v, s) for d in c['datasets'] for v in c['cohort_variants'][d]
                 for s in c['training']['seeds']]
        self.assertEqual(len(pairs), 15)
        self.assertEqual({(d, v) for d, v, s in pairs},
                         {(d, 'all') for d in c['datasets']})


if __name__ == '__main__':
    unittest.main()
