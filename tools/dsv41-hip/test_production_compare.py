import unittest
import production_compare as p

class ProfileTests(unittest.TestCase):
 def test_original_path_stays_original_and_source_template_is_unchanged(self):
  original='MODEL=preserved\nWRAP0="existing-wrapper"\n';before=original
  text=p.config_text(original,'original','private-case')
  self.assertEqual(original,before)
  self.assertTrue(text.startswith(original))
  self.assertIn("DEPLOY_DIR='$HOME/tfp/deploy-1m-vision/19e0e7d66b38'",text)
  self.assertNotIn('deploy/dma-adaptive-cadence-v1',text)
  self.assertIn("PROMPT_DISK_DIR='$HOME/tfp/prefill-optimization/private-cache/private-case'",text)
 def test_new_off_and_on_share_native_build_but_have_valid_different_transport_settings(self):
  for mode in('dma_off','dma_on'):
   self.assertIn('deploy/dma-adaptive-cadence-v1',p.config_text('',mode,'case'))
  self.assertEqual(p.settings('dma_off')['TF_COLL_BULK_PRODUCER_TILES'],'1')
  self.assertEqual(p.settings('dma_off')['TF_COLL_BULK_INFLIGHT'],'1')
  self.assertEqual(p.settings('dma_on')['TF_COLL_BULK_PRODUCER_TILES'],'2')
  self.assertEqual(p.settings('dma_on')['TF_COLL_BULK_INFLIGHT'],'2')
 def test_overrides_follow_existing_wrapper(self):
  text=p.config_text('WRAP0="old-inner-env"\n','dma_on','case')
  self.assertIn('WRAP0="${WRAP0:-} /usr/bin/env -u ',text)
  self.assertLess(text.index('old-inner-env'),text.index('TF_COLL_BULK=rdma_dmabuf'))

if __name__=='__main__':unittest.main()
