"""Pure-CPU unit tests for Twitter text preprocessors in tweet_topic.addons."""

from __future__ import annotations

import unittest

from tweet_topic.addons.custom_preprocessor_addon import (
    BERTweetCleaner,
    TweetErrorFixCleaner,
    TweetTextCleaner,
    TweetTextCleanerV2,
    TwitterRobertaCleaner,
    TwitterRobertaErrorFixCleaner,
)
from tweet_topic.core.registry import get_preprocessor


class TestTweetErrorFixCleaner(unittest.TestCase):
    def setUp(self) -> None:
        self.cleaner = TweetErrorFixCleaner()

    def test_registered_in_preprocessor_registry(self) -> None:
        expected = {
            "tweet_error_fix_cleaner": TweetErrorFixCleaner,
            "twitter_roberta_error_fix_cleaner": TwitterRobertaErrorFixCleaner,
            "tweet_text_cleaner": TweetTextCleaner,
            "tweet_text_cleaner_v2": TweetTextCleanerV2,
            "twitter_roberta_cleaner": TwitterRobertaCleaner,
            "bertweet_cleaner": BERTweetCleaner,
        }
        for name, cls in expected.items():
            self.assertIs(get_preprocessor(name), cls)

    def test_strips_entity_wrappers_and_normalizes_masks(self) -> None:
        raw = ["Watch {@Teofimo Lopez@} live with {{USERNAME}} at {{URL}}"]
        out = self.cleaner.transform(raw)[0]
        self.assertNotIn("{@", out)
        self.assertNotIn("@}", out)
        self.assertIn("Teofimo Lopez", out)
        self.assertIn("@user", out)
        self.assertIn("http", out)

    def test_splits_underscored_handle(self) -> None:
        out = self.cleaner.transform(["Shoutout @john_doe_official"])[0]
        self.assertEqual(out, "Shoutout @user john doe official")

    def test_restores_broken_contractions_and_possessives(self) -> None:
        raw = ["I m sure it s true we don t miss Gorman s speech"]
        out = self.cleaner.transform(raw)[0]
        self.assertIn("I'm", out)
        self.assertIn("it's", out)
        self.assertIn("don't", out)
        self.assertIn("Gorman's", out)

    def test_splits_glued_camelcase_and_lowercase_hashtags(self) -> None:
        out = self.cleaner.transform(["New bag#JanSport #NBAFinals #blacklivesmatter"])[0]
        self.assertNotIn("#", out)
        self.assertIn("bag Jan Sport", out)
        self.assertIn("NBA Finals", out)
        self.assertIn("black lives matter", out)

    def test_normalizes_smart_quotes_dashes_and_repeated_punctuation(self) -> None:
        raw = ["\u201cGreat\u201d\u2014it\u2019s wild!!! Really???"]
        out = self.cleaner.transform(raw)[0]
        self.assertEqual(out, '"Great" - it\'s wild! Really?')

    def test_deduplicates_and_verbalizes_emojis(self) -> None:
        raw = ["Goal \u26bd\u26bd\u26bd tonight \U0001f3c6"]
        out = self.cleaner.transform(raw)[0]
        self.assertNotIn("\u26bd", out)
        self.assertNotIn("\U0001f3c6", out)
        self.assertEqual(out.count("soccer"), 1)
        self.assertIn("trophy", out)

    def test_strips_invisible_format_chars_and_collapses_whitespace(self) -> None:
        raw = ["  Hello\u200b\ufeff   world\ufe0f\u200d   "]
        self.assertEqual(self.cleaner.transform(raw), ["Hello world"])

    def test_handles_empty_and_batch_inputs(self) -> None:
        self.assertEqual(self.cleaner.transform(["", "   ", "plain text"]), ["", "", "plain text"])


class TestCompanionCleaners(unittest.TestCase):
    def test_twitter_roberta_error_fix_preserves_deduped_native_emoji(self) -> None:
        cleaner = TwitterRobertaErrorFixCleaner()
        out = cleaner.transform(["Win \u26bd\u26bd #NBAFinals"])[0]
        self.assertEqual(out, "Win \u26bd NBA Finals")

    def test_v2_cleaner_neutralizes_heart_bias_and_keeps_hashtag_prefix(self) -> None:
        cleaner = TweetTextCleanerV2()
        out = cleaner.transform(["\u2764\u2764 #ClimateChange"])[0]
        self.assertIn("love", out)
        self.assertNotIn("relationship", out)
        self.assertIn("#Climate Change", out)

    def test_base_and_backbone_cleaners(self) -> None:
        self.assertIn("http link", TweetTextCleaner().transform(["{{URL}}"])[0])
        self.assertEqual(TwitterRobertaCleaner().transform(["{{USERNAME}} {{URL}}"]), ["@user http"])
        self.assertEqual(BERTweetCleaner().transform(["{{USERNAME}} {{URL}}"]), ["@USER HTTPURL"])


if __name__ == "__main__":
    unittest.main()
