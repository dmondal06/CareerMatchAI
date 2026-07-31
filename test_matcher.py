import unittest

from matcher import analyze_match, extract_skills


class MatcherTests(unittest.TestCase):
    def test_extracts_aliases_and_skills(self):
        skills = extract_skills("Built NodeJS services on Google Cloud Platform with Python.")
        self.assertEqual(skills, {"node.js", "gcp", "python"})

    def test_perfect_skill_coverage(self):
        result = analyze_match(
            "Python engineer experienced with React and AWS.",
            "Seeking a Python engineer with React and AWS.",
        )
        self.assertEqual(result.skill_score, 100)
        self.assertEqual(result.missing_skills, ())

    def test_identifies_missing_skills(self):
        result = analyze_match(
            "Java developer with SQL experience.",
            "Seeking Java, SQL, Docker, and Kubernetes experience.",
        )
        self.assertEqual(result.matched_skills, ("java", "sql"))
        self.assertEqual(result.missing_skills, ("docker", "kubernetes"))

    def test_rejects_empty_input(self):
        with self.assertRaises(ValueError):
            analyze_match("", "Python developer")


if __name__ == "__main__":
    unittest.main()
