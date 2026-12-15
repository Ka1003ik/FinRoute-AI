"""Bank-review playbooks keyed by the classifier's product categories."""

from __future__ import annotations


_ACTIONS_BY_PRODUCT: dict[str, tuple[str, ...]] = {
    "Checking or savings account": (
        "Check transaction, authorization, and posting records for the reported account activity.",
        "Trace any payment or transfer using the bank's approved payment-channel workflow.",
        "Explain applicable dispute, correction, or account-security options under bank policy.",
        "Refer suspected account takeover or unresolved fraud indicators to the specialist team.",
    ),
    "Credit card": (
        "Review transaction, payment, fee, and billing records relevant to the complaint.",
        "For a merchant or charge dispute, identify the appropriate dispute workflow and evidence.",
        "Explain available billing correction or dispute options under bank policy.",
        "Refer suspected card compromise or a complex dispute to the appropriate specialist.",
    ),
    "Credit reporting or other personal consumer reports": (
        "Compare the reported information with verified account records and documents supplied.",
        "Review the bank's approved credit-reporting dispute and correction workflow.",
        "If an error is confirmed, follow the approved process for correcting furnished information.",
        "Refer identity, ownership, or multi-party reporting disputes for specialist review.",
    ),
    "Debt collection": (
        "Verify the account, balance, creditor or owner, and collection authority against records.",
        "Review the complaint's payment history and relevant dispute or contact records.",
        "Apply the bank's approved debt-validation and dispute-handling workflow.",
        "Refer disputed ownership, identity concerns, or formal notices to a specialist.",
    ),
    "Debt or credit management": (
        "Review the relevant agreement, fees, payment allocations, and service records.",
        "Check whether the service delivered matches the customer's account and documented expectations.",
        "Explain available correction, cancellation, or referral options under the applicable agreement.",
        "Refer unclear terms or disputed third-party services for specialist review.",
    ),
    "Money transfer, virtual currency, or money service": (
        "Trace the payment using its reference, status, destination, and processing records.",
        "Check whether the payment is pending, held, returned, or completed before advising next steps.",
        "Explain cancellation, recovery, or dispute options only where the payment channel permits them.",
        "Refer suspected unauthorized transfers or unresolved cross-provider cases for review.",
    ),
    "Mortgage": (
        "Reconcile servicing, payment, escrow, fee, and statement records for the reported period.",
        "Check whether a payment or account change was received and applied correctly.",
        "Explain applicable correction or assistance pathways using the bank's approved materials.",
        "Refer servicing disputes or requests involving specialized assistance to the mortgage team.",
    ),
    "Payday loan, title loan, personal loan, or advance loan": (
        "Review the agreement, payment schedule, fees, and payment-authorization records.",
        "Verify payment posting and the balance calculation against the account history.",
        "Explain available repayment, correction, or dispute options under the actual agreement and policy.",
        "Refer disputed terms, fees, or collection activity for specialist review.",
    ),
    "Prepaid card": (
        "Check card status, loads, transactions, holds, and access restrictions relevant to the complaint.",
        "Trace the reported transaction or load using the available reference and processing records.",
        "Explain applicable dispute, access-restoration, or replacement options under bank policy.",
        "Refer suspected unauthorized use or unresolved access problems to the card team.",
    ),
    "Student loan": (
        "Verify the servicer, payment allocation, balance, and account status in the relevant records.",
        "Check the reported repayment or enrollment status against current account information.",
        "Share program or repayment options only from approved, current bank resources.",
        "Refer repayment-program eligibility or servicing disputes to a qualified specialist.",
    ),
    "Vehicle loan or lease": (
        "Review the agreement, payment history, fees, payoff figures, and related account records.",
        "Verify that reported payments or account changes were received and applied correctly.",
        "Explain applicable correction or dispute options under the agreement and bank policy.",
        "Refer lease-condition, title, or complex payoff disputes to the appropriate team.",
    ),
}


def get_suggested_actions(product: str) -> tuple[str, ...]:
    """Return category-level staff actions; these are not case determinations."""
    try:
        return _ACTIONS_BY_PRODUCT[product]
    except KeyError as exc:
        raise ValueError(f"No review playbook is configured for product: {product}") from exc
