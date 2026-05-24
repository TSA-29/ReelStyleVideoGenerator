import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "ReelStyle Series Generator",
  description: "Generate connected AI micro-drama episodes in a dark production studio.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="h-full antialiased">
      <body className="min-h-full flex flex-col">{children}</body>
    </html>
  );
}
