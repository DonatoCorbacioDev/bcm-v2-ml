"""The contract fields an extractor may propose, as BCM's backend names them."""

from enum import Enum


class Field(str, Enum):
    """Same names as ContractTermsDTO.Field in the backend."""

    AUTO_RENEW = "AUTO_RENEW"
    NOTICE_DAYS = "NOTICE_DAYS"
    RENEWAL_MONTHS = "RENEWAL_MONTHS"
    START_DATE = "START_DATE"
    END_DATE = "END_DATE"


#: The key each field has in the corpus' "expected" objects.
CORPUS_KEYS: dict[Field, str] = {
    Field.AUTO_RENEW: "autoRenew",
    Field.NOTICE_DAYS: "noticeDays",
    Field.RENEWAL_MONTHS: "renewalMonths",
    Field.START_DATE: "startDate",
    Field.END_DATE: "endDate",
}

#: A wrong value on these costs money: a missed notice deadline renews the
#: contract for another period. A wrong start date does not move a deadline.
CRITICAL_FIELDS: frozenset[Field] = frozenset(
    {Field.AUTO_RENEW, Field.NOTICE_DAYS, Field.RENEWAL_MONTHS, Field.END_DATE}
)
