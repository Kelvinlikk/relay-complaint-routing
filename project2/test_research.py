import unittest
from drafting import check_record_amounts
class AmountTests(unittest.TestCase):
    def test_cited_record_only(self):
        ev=[('N1','Customer statement','I lost $680.'),('R1','Matched record','A: posted / $68.00'),('R2','Matched record','B: posted / $15.00')]
        check_record_amounts('The $68 entry needs review.',ev,['N1','R1','P1'])
        for reply in ('Please check the $15 entry.','The $680 entry is recorded.'):
            with self.assertRaises(ValueError):check_record_amounts(reply,ev,['N1','R1','P1'])
    def test_formatted_and_no_record(self):
        ev=[('R1','Matched record','A: applied / $1,230.50')]
        check_record_amounts('Please check the $1230.50 payment.',ev,['R1'])
        with self.assertRaises(ValueError):check_record_amounts('We see $1,230.51.',ev,['R1'])
        check_record_amounts('Could you provide the payment date?',[],[])
