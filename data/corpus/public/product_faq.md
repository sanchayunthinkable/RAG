# Northwind Cloud Storage FAQ

## Plans and pricing
Northwind Cloud Storage offers three plans. The Starter plan includes 100 GB of storage for $5 per month. The Team plan includes 2 TB of shared storage for $40 per month and supports up to 25 users. The Enterprise plan has custom storage limits and pricing and includes single sign-on (SSO) and audit logs.

## Data durability and regions
Objects are replicated across three availability zones within a region. Northwind designs for 99.999999999% (eleven nines) annual durability. Customers can choose the EU (Frankfurt) or US (Ohio) region when creating a workspace; the region cannot be changed after creation.

## Uptime commitment
The service level agreement (SLA) commits to 99.9% monthly uptime for Team plans and 99.95% for Enterprise plans. If uptime falls below the commitment, customers receive service credits of 10% of the monthly fee for each 0.1% below target, capped at 50%.

## Deleting data
Deleted files stay in the trash for 30 days and can be restored by any workspace admin. After 30 days they are permanently purged and cannot be recovered by support.
